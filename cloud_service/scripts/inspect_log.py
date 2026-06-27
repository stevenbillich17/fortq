import re
log = open('noisy_results/exp1_run.log', encoding='utf-8', errors='replace').read()
parts = re.split(r'(\[run_exp1\] ===== TRAIN .*? =====)', log)
banner_re = re.compile(r'TRAIN\s+p=([0-9.e\-+]+)\s+seed=(\d+)\s+->\s+(\S+)')
ep_re = re.compile(r'Ep (\d+)/(\d+) \| train loss=([0-9.]+) f1=[0-9.]+ \| val loss=[0-9.]+ p=[0-9.]+ r=[0-9.]+ f1=[0-9.]+ auprc=([0-9.]+) \(thr=([0-9.]+)\)')
done_re = re.compile(r'\[run_exp1\] DONE\s+p=([0-9.e\-+]+)\s+seed=(\d+)\s+auprc=([0-9.]+)\s+elapsed=([0-9.]+)')

for i in range(1, len(parts), 2):
    banner = parts[i]
    body   = parts[i+1] if i+1 < len(parts) else ''
    m_b = banner_re.search(banner)
    if not m_b: continue
    p, seed, fname = m_b.group(1), m_b.group(2), m_b.group(3)
    eps = ep_re.findall(body)
    n_eps = len(eps)
    last_ep = eps[-1] if eps else None
    best_epoch, best_auprc = None, -1.0
    for ep in eps:
        ep_num = int(ep[0]); auprc = float(ep[3])
        if auprc > best_auprc:
            best_auprc = auprc; best_epoch = ep_num
    m_done = done_re.search(body)
    done_str = 'DONE' if m_done else 'INTERRUPTED'
    last_train_loss = last_ep[2] if last_ep else 'NA'
    print(f'p={p:>7}  seed={seed}  epochs_logged={n_eps:>2}/12  best_ep={best_epoch}  best_auprc={best_auprc:.4f}  train_loss_final={last_train_loss}  status={done_str}')
