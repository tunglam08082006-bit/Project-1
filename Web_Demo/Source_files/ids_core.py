"""Lõi của chương trình thử nghiệm Project 1 (tuần 10-11).

Đọc CSV NetFlow (định dạng NF-UNSW-NB15-v3), tiền xử lý giống lúc huấn luyện, phân loại bằng mô hình đã xuất,
giải thích quyết định của Decision Tree, thống kê cảnh báo và tính chỉ số khi file có nhãn.
Module này không phụ thuộc Streamlit, nên có thể dùng riêng:  python ids_core.py duong_dan.csv
"""
from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

LABEL_COLS = ['Label', 'Attack']
IP_COLS = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR']
DISPLAY_COLS = ['IPV4_SRC_ADDR', 'L4_SRC_PORT', 'IPV4_DST_ADDR', 'L4_DST_PORT', 'PROTOCOL', 'L7_PROTO',
                'IN_BYTES', 'OUT_BYTES', 'IN_PKTS', 'OUT_PKTS', 'FLOW_DURATION_MILLISECONDS']
PROTO_NAMES = {1: 'ICMP', 6: 'TCP', 17: 'UDP', 47: 'GRE', 58: 'ICMPv6', 132: 'SCTP'}
PORT_NAMES = {20: 'ftp-data', 21: 'ftp', 22: 'ssh', 23: 'telnet', 25: 'smtp', 53: 'dns', 80: 'http', 110: 'pop3',
              111: 'sunrpc', 123: 'ntp', 137: 'netbios-ns', 139: 'netbios-ssn', 143: 'imap', 161: 'snmp',
              179: 'bgp', 443: 'https', 445: 'microsoft-ds', 514: 'syslog', 520: 'rip', 1723: 'pptp',
              3306: 'mysql', 5060: 'sip'}
EASY_BENIGN_SUBNET = '59.166.0'   # subnet chiếm ~99% Benign của NF-UNSW-NB15; Benign ngoài subnet này = "Benign khó"


# ---- mô hình ----
class TreeModel:
    """Decision Tree đọc từ JSON; dự đoán bằng numpy, cho kết quả giống sklearn predict_proba."""
    kind = 'tree_json'

    def __init__(self, spec: dict):
        assert spec.get('format') == 'p1-decision-tree-v1', 'Sai định dạng file cây'
        self.feature_names = list(spec['feature_names'])
        self.left = np.asarray(spec['children_left'], dtype=np.int64)
        self.right = np.asarray(spec['children_right'], dtype=np.int64)
        self.feature = np.asarray(spec['feature'], dtype=np.int64)
        self.threshold = np.asarray(spec['threshold'], dtype=np.float64)
        self.p_attack = np.asarray(spec['p_attack'], dtype=np.float64)
        self.n_samples = np.asarray(spec['n_node_samples'], dtype=np.int64)
        self.max_depth = int(spec['max_depth'])
        self.importances = dict(spec.get('feature_importances', {}))
        self.n_nodes = len(self.left)
        # p_attack là tỷ lệ Attack đã nhân class_weight, không phải tỷ lệ thô
        self._spec_keys = set(spec)
        self.raw_attack = (np.asarray(spec['raw_attack_fraction'], dtype=np.float64)
                           if 'raw_attack_fraction' in spec else None)
        self.set_weight_attack(float(spec.get('weight_attack', 1.0)))

    def set_weight_attack(self, w: float) -> None:
        """Đặt trọng số lớp Attack lúc huấn luyện và tính tỷ lệ Attack thô tại mỗi nút:
        raw = q / (w + (1 - w)·q), với q là tỷ lệ có trọng số (p_attack)."""
        self.weight_attack = float(w)
        if self.raw_attack is None or 'raw_attack_fraction' not in getattr(self, '_spec_keys', ()):
            q = self.p_attack
            with np.errstate(divide='ignore', invalid='ignore'):
                raw = q / (w + (1.0 - w) * q)
            self.raw_attack = np.where(q > 0, raw, 0.0)

    def apply(self, X: np.ndarray) -> np.ndarray:
        """Chỉ số lá cho từng dòng (giống sklearn tree.apply)."""
        n = X.shape[0]
        node = np.zeros(n, dtype=np.int64)
        rows = np.arange(n)
        for _ in range(self.max_depth + 1):
            leaf = self.left[node] == -1
            if leaf.all():
                break
            f = np.where(leaf, 0, self.feature[node])
            go_left = X[rows, f] <= self.threshold[node]
            node = np.where(leaf, node, np.where(go_left, self.left[node], self.right[node]))
        return node

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.p_attack[self.apply(X)]

    def explain(self, x: np.ndarray) -> pd.DataFrame:
        """Đường đi qua cây của MỘT flow: mỗi bước là một điều kiện."""
        steps, node, depth = [], 0, 0
        while self.left[node] != -1:
            f = int(self.feature[node]); t = float(self.threshold[node]); v = float(x[f])
            left = v <= t
            steps.append(dict(buoc=depth + 1, dac_trung=self.feature_names[f], gia_tri_flow=v,
                              dieu_kien=f"{'≤' if left else '>'} {t:.6g}",
                              so_flow_train_tai_nut=int(self.n_samples[node]),
                              diem_attack_co_trong_so=float(self.p_attack[node]),
                              ty_le_attack_tho=float(self.raw_attack[node])))
            node = int(self.left[node] if left else self.right[node]); depth += 1
        steps.append(dict(buoc=depth + 1, dac_trung='(lá)', gia_tri_flow=math.nan, dieu_kien='kết luận',
                          so_flow_train_tai_nut=int(self.n_samples[node]),
                          diem_attack_co_trong_so=float(self.p_attack[node]),
                          ty_le_attack_tho=float(self.raw_attack[node])))
        out = pd.DataFrame(steps)
        out['uoc_tinh_so_flow_attack_train'] = (out.so_flow_train_tai_nut * out.ty_le_attack_tho).round().astype(int)
        return out


class ForestModel:
    """Random Forest đọc từ JSON (danh sách cây); điểm = trung bình điểm các cây, giống sklearn predict_proba."""
    kind = 'forest_json'

    def __init__(self, spec: dict):
        assert spec.get('format') == 'p1-random-forest-v1', 'Sai định dạng file rừng'
        self.feature_names = list(spec['feature_names'])
        self.trees = [TreeModel(dict(t, format='p1-decision-tree-v1', feature_names=self.feature_names))
                      for t in spec['trees']]
        self.importances = dict(spec.get('feature_importances', {}))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros(X.shape[0], dtype=np.float64)
        for t in self.trees:
            out += t.predict_proba(X)
        return out / len(self.trees)

    def explain(self, x):
        return None


class XGBModel:
    """XGBoost đọc từ file JSON của xgboost (cần cài thư viện xgboost)."""
    kind = 'xgboost_json'

    def __init__(self, path: Path, feature_names: list[str]):
        import xgboost as xgb   # chỉ cần khi dùng XGBoost
        self._xgb = xgb
        self.booster = xgb.Booster()
        self.booster.load_model(str(path))
        self.feature_names = list(feature_names)
        self.importances = {k: float(v) for k, v in self.booster.get_score(importance_type='gain').items()}

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        d = self._xgb.DMatrix(X, feature_names=self.feature_names)
        return self.booster.predict(d)

    def explain(self, x):
        return None


@dataclass
class LoadedModel:
    name: str
    model: object
    features: list
    medians: dict
    threshold: float
    info: dict = field(default_factory=dict)


def load_models(model_dir: str | Path) -> tuple[dict, dict, list]:
    """Trả về (các mô hình nạp được, metadata, cảnh báo)."""
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / 'metadata.json').read_text(encoding='utf-8'))
    models, warnings = {}, []
    for name, m in meta['models'].items():
        path = model_dir / m['file']
        if not path.is_file():
            warnings.append(f'{name}: chưa có file {m["file"]} trong {model_dir}.')
            continue
        try:
            if m['kind'] in ('tree_json', 'forest_json'):
                opener = gzip.open if path.name.endswith('.gz') else open
                with opener(path, 'rt', encoding='utf-8') as fh:
                    spec = json.load(fh)
                obj = TreeModel(spec) if m['kind'] == 'tree_json' else ForestModel(spec)
                if m['kind'] == 'tree_json':
                    obj.set_weight_attack(float(m.get('weight_attack', 1.0)))
                assert obj.feature_names == m['features'], 'Danh sách đặc trưng của mô hình khác metadata'
            elif m['kind'] == 'xgboost_json':
                obj = XGBModel(path, m['features'])
            else:
                raise ValueError(m['kind'])
        except ImportError:
            warnings.append(f'{name}: cần cài thư viện xgboost (pip install xgboost) để dùng mô hình này.')
            continue
        models[name] = LoadedModel(name, obj, list(m['features']), dict(m['medians']), float(m['threshold']), m)
    return models, meta, warnings


# ---- dữ liệu vào ----
CONTEXT_COLS = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR', 'L4_SRC_PORT', 'L4_DST_PORT', 'PROTOCOL', 'L7_PROTO',
                'IN_BYTES', 'OUT_BYTES', 'IN_PKTS', 'OUT_PKTS', 'FLOW_DURATION_MILLISECONDS', 'FLOW_START_MILLISECONDS',
                'Label', 'Attack']


def needed_columns(models: dict) -> list[str]:
    """Các cột chương trình thực sự dùng: đặc trưng của mọi mô hình + cột ngữ cảnh + nhãn."""
    cols = []
    for lm in models.values():
        cols += lm.features
    return list(dict.fromkeys(cols + CONTEXT_COLS))


def read_flows(source, nrows: int | None = None, sample: int | None = None, usecols: list[str] | None = None,
               seed: int = 202416541, chunksize: int = 500_000, progress=None) -> pd.DataFrame:
    """Đọc CSV NetFlow (đường dẫn hoặc file tải lên). Giữ nguyên giá trị gốc, kể cả Inf/NaN.

    - nrows: chỉ đọc N dòng đầu.
    - sample: lấy mẫu ngẫu nhiên đúng N flow trải đều toàn bộ file. File được đọc theo từng phần
      (chunksize dòng), nên dùng được với file nhiều GB mà RAM chỉ cần cỡ N dòng.
    - usecols: chỉ giữ các cột cần thiết để giảm RAM (cột không có trong file được bỏ qua).
    """
    name = str(getattr(source, 'name', source)).lower()
    comp = 'gzip' if name.endswith('.gz') else ('zip' if name.endswith('.zip') else 'infer')
    keep = None
    if usecols is not None:
        want = {c.strip() for c in usecols}
        keep = lambda c: str(c).strip() in want
    if sample:
        rng = np.random.default_rng(seed)
        best, total = None, 0
        for chunk in pd.read_csv(source, usecols=keep, low_memory=False, compression=comp, chunksize=chunksize):
            chunk = chunk.copy()
            chunk['_k'] = rng.random(len(chunk))
            total += len(chunk)
            best = chunk if best is None else pd.concat([best, chunk], ignore_index=True)
            if len(best) > sample:
                best = best.nsmallest(sample, '_k')
            if progress:
                progress(total)
        df = best.sort_index().drop(columns='_k').reset_index(drop=True) if best is not None else pd.DataFrame()
        df.attrs['tong_so_dong_trong_file'] = total
    else:
        df = pd.read_csv(source, nrows=nrows, usecols=keep, low_memory=False, compression=comp)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def check_columns(df: pd.DataFrame, features: list[str]) -> list[str]:
    return [c for c in features if c not in df.columns]


def prepare(df: pd.DataFrame, features: list[str], medians: dict) -> tuple[np.ndarray, dict]:
    """Giống huấn luyện: đổi sang số, ±Inf → thiếu, điền median học trên train."""
    missing = check_columns(df, features)
    if missing:
        raise ValueError('File thiếu cột đầu vào của mô hình: ' + ', '.join(missing))
    sub = df[features].apply(pd.to_numeric, errors='coerce').astype('float64')
    arr = np.array(sub.to_numpy(), dtype=np.float64, copy=True)
    n_inf = int(np.isinf(arr).sum())
    arr[np.isinf(arr)] = np.nan
    n_nan = int(np.isnan(arr).sum())
    med = np.array([float(medians[f]) for f in features])
    nan_r, nan_c = np.where(np.isnan(arr))
    arr[nan_r, nan_c] = med[nan_c]
    return arr.astype(np.float32), dict(o_inf=n_inf, o_thieu_hoac_inf=n_nan)


def add_context(df: pd.DataFrame) -> pd.DataFrame:
    """Cột phụ để thống kê: subnet, tên giao thức, dịch vụ theo cổng đích. Không đưa vào mô hình."""
    out = pd.DataFrame(index=df.index)
    if 'IPV4_SRC_ADDR' in df:
        out['src_subnet'] = df.IPV4_SRC_ADDR.astype(str).str.rsplit('.', n=1).str[0]
    if 'IPV4_DST_ADDR' in df:
        out['dst_subnet'] = df.IPV4_DST_ADDR.astype(str).str.rsplit('.', n=1).str[0]
    if 'PROTOCOL' in df:
        p = pd.to_numeric(df.PROTOCOL, errors='coerce')
        out['giao_thuc'] = p.map(PROTO_NAMES).fillna(p.astype('Int64').astype(str))
    if 'L4_DST_PORT' in df:
        port = pd.to_numeric(df.L4_DST_PORT, errors='coerce').astype('Int64')
        out['cong_dich'] = port
        out['dich_vu'] = port.map(PORT_NAMES).fillna('khác')
    return out


def has_labels(df: pd.DataFrame) -> bool:
    return 'Label' in df.columns and pd.to_numeric(df['Label'], errors='coerce').isin([0, 1]).all()


# ---- phân loại ----
def classify(df: pd.DataFrame, lm: LoadedModel, threshold: float | None = None) -> tuple[pd.DataFrame, dict]:
    thr = lm.threshold if threshold is None else float(threshold)
    X, prep = prepare(df, lm.features, lm.medians)
    score = lm.model.predict_proba(X)
    res = add_context(df)
    res.insert(0, 'diem_attack', score.astype(float))
    res.insert(1, 'canh_bao', score >= thr)
    if has_labels(df):
        res['nhan_that'] = pd.to_numeric(df['Label']).astype(int).to_numpy()
        res['loai_tan_cong'] = df['Attack'].astype(str).to_numpy() if 'Attack' in df else ''
        res['ket_qua'] = np.select(
            [res.canh_bao & (res.nhan_that == 1), res.canh_bao & (res.nhan_that == 0),
             ~res.canh_bao & (res.nhan_that == 1)], ['TP', 'FP', 'FN'], 'TN')
    return res, dict(threshold=thr, X=X, **prep)


def metrics(res: pd.DataFrame) -> dict | None:
    if 'nhan_that' not in res:
        return None
    k = res.ket_qua.value_counts()
    tp, fp, fn, tn = (int(k.get(c, 0)) for c in ('TP', 'FP', 'FN', 'TN'))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else float('nan')
    out = dict(flows=len(res), benign=tn + fp, attack=tp + fn, TP=tp, FP=fp, FN=fn, TN=tn,
               precision=prec, recall=rec, f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
               accuracy=(tp + tn) / len(res) if len(res) else float('nan'),
               fpr=fp / (fp + tn) if fp + tn else float('nan'),
               fp_moi_100k_benign=1e5 * fp / (fp + tn) if fp + tn else float('nan'))
    if 'src_subnet' in res:
        hard = (res.nhan_that == 0) & (res.src_subnet != EASY_BENIGN_SUBNET)
        out.update(benign_kho=int(hard.sum()), fp_benign_kho=int((hard & res.canh_bao).sum()),
                   fpr_benign_kho=float((hard & res.canh_bao).sum() / hard.sum()) if hard.sum() else float('nan'))
    return out


def alert_summary(res: pd.DataFrame) -> dict:
    n = len(res); a = int(res.canh_bao.sum())
    return dict(flows=n, canh_bao=a, ty_le_canh_bao=a / n if n else float('nan'))


def group_table(res: pd.DataFrame, col: str, mask: pd.Series | None = None, top: int = 10) -> pd.DataFrame:
    """Số flow và số cảnh báo theo nhóm; nếu có nhãn: thêm FP, FN, tỷ lệ FP trong nhóm Benign."""
    if col not in res:
        return pd.DataFrame()
    r = res if mask is None else res[mask]
    if 'ket_qua' in r:
        r = r.assign(_fp=(r.ket_qua == 'FP'), _fn=(r.ket_qua == 'FN'), _ben=(r.nhan_that == 0))
    g = r.groupby(col, dropna=False)
    t = pd.DataFrame({'so_flow': g.size(), 'canh_bao': g['canh_bao'].sum()})
    t['ty_le_canh_bao_%'] = 100 * t.canh_bao / t.so_flow
    if 'ket_qua' in r:
        t['FP'] = g['_fp'].sum(); t['FN'] = g['_fn'].sum(); ben = g['_ben'].sum()
        t['ty_le_FP_trong_Benign_%'] = 100 * t.FP / ben.where(ben > 0)
        t = t.sort_values(['FP', 'canh_bao'], ascending=False)
    else:
        t = t.sort_values('canh_bao', ascending=False)
    return t.head(top)


def per_attack_recall(res: pd.DataFrame) -> pd.DataFrame:
    if 'ket_qua' not in res:
        return pd.DataFrame()
    a = res[res.nhan_that == 1]
    g = a.groupby('loai_tan_cong')
    t = pd.DataFrame({'so_flow': g.size(), 'phat_hien': g.canh_bao.sum()})
    t['bo_sot'] = t.so_flow - t.phat_hien
    t['recall'] = t.phat_hien / t.so_flow
    return t.sort_values('recall')


def score_histogram(res: pd.DataFrame, bins: int = 20) -> pd.DataFrame:
    edges = np.linspace(0, 1, bins + 1)
    lab = [f'{edges[i]:.2f}–{edges[i+1]:.2f}' for i in range(bins)]
    idx = np.clip(np.digitize(res.diem_attack.to_numpy(), edges[1:-1]), 0, bins - 1)
    if 'nhan_that' in res:
        t = pd.crosstab(pd.Categorical(np.array(lab)[idx], categories=lab), res.nhan_that.map({0: 'Benign', 1: 'Attack'}))
        return t.reindex(lab).fillna(0).astype(int)
    return pd.Series(np.bincount(idx, minlength=bins), index=lab, name='so_flow').to_frame()


def top_importances(lm: LoadedModel, k: int = 15) -> pd.DataFrame:
    imp = pd.Series(lm.model.importances, dtype=float)
    if imp.empty:
        return pd.DataFrame()
    imp = imp / imp.sum()
    return imp.sort_values(ascending=False).head(k).rename('do_quan_trong').to_frame()


def compare_models(df: pd.DataFrame, models: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chạy mọi mô hình trên cùng dữ liệu, mỗi mô hình ở ngưỡng mặc định của nó.
    Trả về (bảng chỉ số theo mô hình, bảng Recall từng loại tấn công theo mô hình)."""
    rows, per_class = [], {}
    for name, lm in models.items():
        res, info = classify(df, lm)
        r = dict(mo_hinh=name, vai_tro=lm.info.get('role', ''), so_dac_trung=len(lm.features),
                 nguong=info['threshold'], **alert_summary(res))
        m = metrics(res)
        if m:
            r.update({k: m[k] for k in ('precision', 'recall', 'f1', 'fpr', 'FP', 'FN', 'TP',
                                        'fp_moi_100k_benign') if k in m})
            if 'fpr_benign_kho' in m:
                r['fpr_benign_kho'] = m['fpr_benign_kho']
            per_class[name] = per_attack_recall(res)['recall']
        rows.append(r)
    table = pd.DataFrame(rows).set_index('mo_hinh')
    pc = pd.DataFrame(per_class) if per_class else pd.DataFrame()
    return table, pc


# ---- dùng dòng lệnh ----
def _main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description='Phân loại file CSV NetFlow bằng mô hình Project 1.')
    p.add_argument('csv'); p.add_argument('--models', default=str(Path(__file__).parent / 'models'))
    p.add_argument('--model', default=None); p.add_argument('--nrows', type=int, default=None)
    p.add_argument('--sample', type=int, default=None, help='lấy mẫu ngẫu nhiên N flow từ toàn bộ file (dùng cho file lớn)')
    p.add_argument('--out', default=None, help='lưu kết quả từng flow ra CSV')
    a = p.parse_args(argv)
    models, meta, warns = load_models(a.models)
    for w in warns:
        print('Lưu ý:', w)
    name = a.model or meta.get('default_model') or next(iter(models))
    lm = models[name]
    df = read_flows(a.csv, a.nrows, sample=a.sample)
    res, info = classify(df, lm)
    print(f'Mô hình: {name} | ngưỡng {info["threshold"]:.4f} | {len(df):,} flow | ô thiếu/Inf đã điền: {info["o_thieu_hoac_inf"]:,}')
    print('Cảnh báo:', alert_summary(res))
    m = metrics(res)
    if m:
        print('Chỉ số:', {k: (round(v, 6) if isinstance(v, float) else v) for k, v in m.items()})
    if a.out:
        pd.concat([df[[c for c in DISPLAY_COLS if c in df]], res], axis=1).to_csv(a.out, index=False)
        print('Đã lưu', a.out)


if __name__ == '__main__':
    _main()
