from fluorescence_diagnostics import *
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
from microscopy_network import SmallUNet, predict, torch
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
device = 'cuda' if torch.cuda.is_available() else 'cpu'
meta, x, n, c, f, y, t = dataset('GAMMA')
tr, va, te = [np.array([i for i, r in enumerate(meta) if r['role'] in roles]) for roles in [('train',), ('validation',), ('test', 'ood_test')]]
xx = np.concatenate([x[:, [0, 2]], n[:, None], c[:, None]], 1)
counts = Counter((meta[i]['well_id'] for i in tr))
weights = np.array([1 / counts[meta[i]['well_id']] for i in tr])
weights /= weights.mean()


def tensor(a):
    return torch.as_tensor(a, device=device, dtype=torch.float32)
history = []
models = defaultdict(list)
for kind in settings['losses']:
    for seed in settings['seeds']:
        torch.manual_seed(seed)
        g = np.random.default_rng(seed)
        model = SmallUNet(4, 1).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=settings['lr'])
        best = np.inf
        for epoch in range(settings['epochs']):
            order = g.permutation(len(tr))
            model.train()
            losses = []
            for j in range(0, len(tr), settings['batch']):
                local = order[j:j + settings['batch']]
                i = tr[local]
                opt.zero_grad()
                pred = model(tensor(xx[i]))[:, 0]
                error = pred - tensor(x[i, 1])
                mask = tensor(f[i])
                nuc = tensor(n[i])
                if kind == 'foreground':
                    per = (error.abs() * mask).sum((1, 2)) / mask.sum((1, 2))
                else:
                    per = (error.abs() * (1 + 2 * mask)).mean((1, 2)) + ((pred * nuc).sum((1, 2)) / nuc.sum((1, 2)) - tensor(t[i])).abs()
                loss = (per * tensor(weights[local])).mean()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            score = np.abs(predict(model, xx[va])[:, 0] - x[va, 1]).mean()
            history.append(dict(method=kind, seed=seed, epoch=epoch + 1, training=np.mean(losses), validation=score, device=device))
            if score < best:
                best = score
                chosen = epoch + 1
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.cpu()
        model.load_state_dict(state)
        models[kind].append(model)
        torch.save(dict(state_dict=state, epoch=chosen, seed=seed, loss=kind, validation=float(best)), out / f'{kind}_loss_{seed}.pt')
        print(kind, seed, chosen, best)
save('loss_validation', history)
np.savez_compressed(out / 'loss_reconstructions.npz', indices=te, ids=np.array([meta[i]['id'] for i in te]), **{k: np.mean([predict(m, xx[te])[:, 0] for m in ms], 0) for k, ms in models.items()})
