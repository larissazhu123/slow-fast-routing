"""Matched-lottery test on the authors' released backbone.

Trains the PRL model from the DS-Frame repository (a SASRec Transformer that adds
latent reasoning steps) on the SASRec Beauty sequences. Fast is the first pass
(reasoning step 0) and Slow is the output after two reasoning steps, scored against
the same item embeddings. The released code has no selector, so the selector here is
the small neural gate from study.py, fed the Fast hidden state only and trained on
each user's penultimate item. study.py then runs the same matched-lottery analysis
as the reduced-scale experiment.

Usage (from this folder):
    python run_real.py                 # full run on the GPU
    python run_real.py --quick         # 2-minute smoke test on a few users
Outputs go to real_results/ (CSVs, figure, logs).
"""
import argparse
import hashlib
import io
import json
import os
import pickle
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
COMMIT = 'c216ec4358f0cc2b834c4069e535cd10c7d8d486'
CODE_URL = ('https://codeload.github.com/ZichenYuan233/'
            f'Recommender-System-as-Slow-and-Fast-Thinkers/zip/{COMMIT}')
DATA_URL = 'https://raw.githubusercontent.com/kang205/SASRec/master/data/Beauty.txt'
DATA_SHA = '3cd3d56cee682f5118f22d0443d5d27116075c719ec83bfdfa3e45df33a95e12'
REASON_STEP = 2
BATCHED_EVAL = """


def _evaluate_batched(self, dataset, topks, metrics):
    model = dataset.model
    model.eval()
    max_topk = max(topks)
    dl = DataLoader(dataset, batch_size=self.eval_batch_size, shuffle=False,
                    num_workers=self.num_workers, collate_fn=dataset.collate_batch,
                    pin_memory=self.pin_memory)
    tops, targets = [], []
    with torch.no_grad():
        for batch in tqdm(dl, leave=False, ncols=100, mininterval=1, desc='Predict'):
            out = model(utils.batch_to_gpu(batch, model.device), stage='infer')
            pred = out['prediction']
            pred[:, -1] = -torch.inf
            tops.append(torch.topk(pred, k=max_topk, dim=1)[1].cpu().numpy())
            targets.append(batch[ITEM_ID].cpu().numpy())
    pos_matrix = np.vstack(tops) == np.concatenate(targets).reshape(-1, 1)
    evaluations = dict()
    for m in metrics:
        for k, res in zip(topks, eval(m)(pos_matrix, topks)):
            evaluations[m + '@' + str(k)] = round(res.mean(), 4)
    return evaluations


BaseRunner.evaluate = _evaluate_batched
"""


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def get_beauty(path):
    if not path.exists():
        log(f'Downloading Beauty.txt to {path}')
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_SHA:
        sys.exit('Beauty.txt is not the SASRec release. Delete it and run again.')
    u, item = np.loadtxt(path, dtype=np.int64).T
    seqs = np.split(item - 1, np.flatnonzero(np.diff(u)) + 1)   # items 0..57288
    return seqs


def get_code(work):
    code = work / 'dsframe_code'
    if not (code / 'main.py').exists():
        log('Downloading the authors\' code at commit ' + COMMIT[:7])
        raw = urllib.request.urlopen(CODE_URL).read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            top = z.namelist()[0].split('/')[0]
            z.extractall(work)
        (work / top).rename(code)
    # The released loss reads cl_loss before assignment when no noisy view exists
    # (the first warmup epochs). Initialise it to zero; nothing else changes.
    prl = code / 'models' / 'PRL.py'
    text = prl.read_text(encoding='utf-8')
    marker = '        # thinking contrastive loss\n'
    fix = '        cl_loss = torch.zeros((), device=logits.device)\n'
    if fix not in text:
        assert marker in text, 'Unexpected PRL.py. Check the commit.'
        prl.write_text(text.replace(marker, fix + marker), encoding='utf-8')
    # The released evaluation keeps every user's scores for every item on the GPU
    # (about 11.6 GB for Beauty) without no_grad. Rank batch by batch instead.
    # Top-k indices, metrics and rounding are unchanged.
    runner = code / 'helpers' / 'BaseRunner.py'
    text = runner.read_text(encoding='utf-8')
    if 'def _evaluate_batched' not in text:
        runner.write_text(text + BATCHED_EVAL, encoding='utf-8')
    # The authors log to swanlab, an online tracker. Replace it with a no-op.
    stub = work / 'stubs'
    stub.mkdir(exist_ok=True)
    (stub / 'swanlab.py').write_text('def init(*a, **k):\n    pass\n\ndef log(*a, **k):\n    pass\n')
    return code, stub


def write_splits(seqs, data_dir):
    """Leave-one-out: test is the last item, valid the penultimate, train every
    earlier position. Users with fewer than three interactions are dropped."""
    data_dir.mkdir(parents=True, exist_ok=True)
    rows = {'train': [], 'valid': [], 'test': []}
    for user, s in enumerate(seqs):
        n = len(s)
        if n < 3:
            continue
        for t in range(1, n - 2):
            rows['train'].append((user, s[t], s[:t]))
        rows['valid'].append((user, s[n - 2], s[:n - 2]))
        rows['test'].append((user, s[n - 1], s[:n - 1]))
    for phase, rs in rows.items():
        with open(data_dir / f'Beauty.{phase}.remap.csv', 'w', newline='') as f:
            f.write('user_id,item_id,history_id\n')
            for user, target, hist in rs:
                f.write(f'{user},{target},{" ".join(map(str, hist))}\n')
        log(f'{phase}: {len(rs)} rows')


def model_args(a):
    return ['--emb_size', str(a.emb_size), '--reason_step', str(REASON_STEP),
            '--dropout', str(a.dropout)]


def train_backbone(a, code, stub, data_root, out, seed):
    weights = out / f'backbone_seed{seed}.pt'
    if weights.exists():
        log(f'Reusing {weights.name}')
        return weights
    cmd = [sys.executable, 'main.py', '--model_name', 'PRL', '--dataset', 'Beauty',
           '--path', str(data_root), '--gpu', a.gpu, '--num_workers', '0',
           '--random_seed', str(seed), '--epoch', str(a.epochs), '--early_stop',
           str(a.early_stop), '--batch_size', str(a.batch_size), '--eval_batch_size',
           str(a.eval_batch_size), '--lr', str(a.lr), '--regenerate', '1',
           '--model_path', str(out / f'backbone_seed{seed}.tmp.pt'),
           '--log_file', str(out / f'train_seed{seed}.log')] + model_args(a)
    env = dict(os.environ, PYTHONPATH=str(stub) + os.pathsep + os.environ.get('PYTHONPATH', ''),
               PYTHONIOENCODING='utf-8')
    log('Training the authors\' PRL backbone. Progress lines follow.')
    subprocess.run(cmd, cwd=code, env=env, check=True)
    (out / f'backbone_seed{seed}.tmp.pt').replace(weights)
    return weights


def extract(a, code, stub, data_root, weights):
    """Return Fast and Slow ranks plus the Fast hidden state for valid and test rows."""
    import torch
    sys.path[:0] = [str(stub), str(code)]
    cwd = os.getcwd()
    os.chdir(code)
    try:
        from helpers.BaseReader import BaseReader
        from models.PRL import PRL
        from utils.constants import ITEM_SEQ, ITEM_SEQ_LEN, ITEM_ID, USER_ID
    finally:
        os.chdir(cwd)
    parser = argparse.ArgumentParser()
    parser = BaseReader.parse_data_args(parser)
    parser = PRL.parse_model_args(parser)
    args = parser.parse_args(['--path', str(data_root), '--dataset', 'Beauty'] + model_args(a))
    use_gpu = a.gpu != '' and torch.cuda.is_available()
    args.device = torch.device('cuda' if use_gpu else 'cpu')
    with open(data_root / 'Beauty' / 'BaseReader.pkl', 'rb') as f:
        corpus = pickle.load(f)
    model = PRL(args, corpus).to(args.device)
    model.load_state_dict(torch.load(weights, map_location=args.device))
    model.eval()
    out = {}
    with torch.no_grad():
        E = model.item_emb.weight
        pad = model.item_num - 1
        for phase in ('valid', 'test'):
            d = corpus.data_dict[phase]
            ranks = {0: [], REASON_STEP: []}
            hidden, users = [], []
            for start in range(0, len(d[ITEM_ID]), a.eval_batch_size):
                sl = slice(start, start + a.eval_batch_size)
                seq = d[ITEM_SEQ][sl].to(args.device)
                lens = d[ITEM_SEQ_LEN][sl].to(args.device)
                target = d[ITEM_ID][sl].to(args.device)
                # Same input construction as PRL.forward.
                mask = seq != pad
                pos = torch.where(mask, torch.cumsum(mask.long(), 1) - 1,
                                  torch.full_like(seq, 50))
                h = model.model(model.item_emb(seq) + model.pos_emb(pos), lens,
                                noise_factor=0.0)                    # (B, steps+1, D)
                for step in ranks:
                    logits = h[:, step] @ E.T / model.temperature
                    logits[:, -1] = -torch.inf                       # padding item
                    t = logits.gather(1, target[:, None])
                    ranks[step].append(((logits > t).sum(1) + 1).cpu())
                hidden.append(h[:, 0].float().cpu())
                users.append(d[USER_ID][sl])
            out[phase] = dict(fast=torch.cat(ranks[0]).numpy(),
                              slow=torch.cat(ranks[REASON_STEP]).numpy(),
                              hidden=torch.cat(hidden).numpy(),
                              user=torch.cat(users).numpy())
    return out


def ndcg10(rank):
    return np.where(rank <= 10, 1 / np.log2(1 + rank), 0.0)


def build_cache(seqs, ex, path):
    """Same layout as cache/branches.npz: features, then history length, mean
    popularity, Fast rank, Slow rank (0 outside the top ten) and target count."""
    eligible = np.array([len(s) >= 5 for s in seqs])
    counts = np.bincount(np.concatenate([s[:-2] for s, e in zip(seqs, eligible) if e]),
                         minlength=max(int(s.max()) for s in seqs) + 1).astype(float)
    mats = {}
    for phase, k, name in (('valid', 2, 'gate'), ('test', 1, 'test')):
        e = ex[phase]
        keep = eligible[e['user']]
        rows = []
        for i in np.flatnonzero(keep):
            s = seqs[e['user'][i]]
            h, y = s[:-k], s[-k]
            rows.append([len(h), counts[h].mean(),
                         e['fast'][i] if e['fast'][i] <= 10 else 0,
                         e['slow'][i] if e['slow'][i] <= 10 else 0, counts[y]])
        mats[name] = np.hstack([e['hidden'][keep], np.array(rows)])
    assert np.array_equal(ex['valid']['user'][eligible[ex['valid']['user']]],
                          ex['test']['user'][eligible[ex['test']['user']]])
    np.savez_compressed(path, **mats)
    return mats


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpu', default='0', help="'' forces CPU")
    p.add_argument('--seed', type=int, default=0, help='backbone seed')
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--early_stop', type=int, default=10)
    p.add_argument('--batch_size', type=int, default=512)
    p.add_argument('--eval_batch_size', type=int, default=512)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--emb_size', type=int, default=256)
    p.add_argument('--dropout', type=float, default=0.5)
    p.add_argument('--quick', action='store_true', help='tiny smoke test')
    a = p.parse_args()

    work = ROOT / ('real_work_quick' if a.quick else 'real_work')
    out = ROOT / ('real_results_quick' if a.quick else 'real_results')
    work.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    seqs = get_beauty(ROOT / 'data' / 'Beauty.txt')
    if a.quick:
        seqs = seqs[:3000]
        a.epochs, a.emb_size = 2, 32
    code, stub = get_code(work)
    data_root = work / 'data'
    write_splits(seqs, data_root / 'Beauty')
    weights = train_backbone(a, code, stub, data_root, out, a.seed)
    log('Scoring Fast and Slow for every user')
    ex = extract(a, code, stub, data_root, weights)

    summary = {}
    for phase in ('valid', 'test'):
        e = ex[phase]
        summary[phase] = {
            'users': int(len(e['user'])),
            'fast_ndcg10': float(ndcg10(e['fast']).mean()),
            'slow_ndcg10': float(ndcg10(e['slow']).mean()),
            'fast_hr10': float((e['fast'] <= 10).mean()),
            'slow_hr10': float((e['slow'] <= 10).mean())}
    summary['paper_sasrec_beauty'] = {'fast_ndcg10': 0.0418, 'slow_ndcg10': 0.0431}
    (out / 'paths.json').write_text(json.dumps(summary, indent=2))
    log('All users, both paths: ' + json.dumps(summary['test']))

    cache = out / f'real_branches_seed{a.seed}.npz'
    mats = build_cache(seqs, ex, cache)
    log(f'Gate rows {mats["gate"].shape}, test rows {mats["test"].shape}')
    sys.path.insert(0, str(ROOT))
    import study
    study.analyze(cache, out / f'seed{a.seed}')
    try:
        import plot
        plot.plot(out / f'seed{a.seed}' / 'runs.csv', out / f'seed{a.seed}' / 'budgets.pdf')
    except Exception as err:                      # the figure is optional
        log(f'Figure skipped: {err}')
    log(f'Done. Results are in {out}')


if __name__ == '__main__':
    main()
