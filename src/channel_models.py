from corrupted_features import corrupt, descriptor, ndi, np
import torch, time
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
SEEDS = [719, 1729, 2719]
CONDITIONS = ['clean'] + [f'{kind}_{level}' for kind in ['blur', 'dropout', 'saturation', 'occlusion', 'boundary'] for level in [1, 2]]
NAMES = ['RF', 'boosting', 'RF_aug', 'boosting_aug', 'uniform', 'attention', 'quality', 'uniform_aug', 'attention_aug', 'RGME_no_stability', 'RGME']


def features(images, n, c):
    d = descriptor(images, n, c)
    x = np.stack([np.c_[d[:, :4], d[:, 4:14]], np.c_[d[:, :4], d[:, 14:24]]], 1)
    quality = []
    for channel in [0, 2]:
        a = images[:, channel]
        lap = np.stack([ndi.laplace(z) for z in a])
        quality.append(np.c_[np.log1p(lap.var((1, 2)) * 100), (a >= 0.99).mean((1, 2)), a.std((1, 2))])
    return (x.astype(np.float32), np.stack(quality, 1).astype(np.float32))


class Model(torch.nn.Module):

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.enc = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(14, 16), torch.nn.ReLU()) for _ in range(2)])
        self.gate = torch.nn.Sequential(torch.nn.Linear(19, 12), torch.nn.Tanh(), torch.nn.Linear(12, 1))
        self.head = torch.nn.Linear(16, 1)

    def forward(self, x, q):
        z = torch.stack([e(x[:, i]) for i, e in enumerate(self.enc)], 1)
        raw = self.gate(torch.cat([z, q], -1)).squeeze(-1)
        if self.kind.startswith('uniform'):
            a = torch.ones_like(raw) / 2
        elif self.kind == 'quality':
            r = torch.sigmoid(q[:, :, 0] - q[:, :, 1] + q[:, :, 2])
            a = r / (r.sum(1, keepdim=True) + 1e-06)
        elif self.kind.startswith('RGME'):
            r = torch.sigmoid(raw)
            a = r / (r.sum(1, keepdim=True) + 1e-06)
        else:
            a = torch.softmax(raw, 1)
        return (self.head((a[:, :, None] * z).sum(1)).squeeze(-1), a)


def fit_channels(images, n, c, y, meta):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    roles = np.array([r['role'] for r in meta])
    wells = np.array([r['well_id'] for r in meta])
    tr = np.where(roles == 'train')[0]
    va = np.where(roles == 'validation')[0]
    for role in set(roles):
        for other in set(roles):
            if role != other:
                assert not set(wells[roles == role]) & set(wells[roles == other])
    clean, qclean = features(images, n, c)
    center = clean[tr].mean(0)
    scale = np.maximum(clean[tr].std(0), 0.001)
    qc = qclean[tr].mean(0)
    qs = np.maximum(qclean[tr].std(0), 0.001)
    counts = np.array([sum(wells[tr] == wells[i]) for i in tr])
    weights = 1 / counts
    weights /= weights.mean()
    results = []
    predictions = []
    gates = []
    counter = []
    runtime = []
    histories = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        which = rng.integers(0, 2, len(y))
        cache = {}
        for condition in CONDITIONS:
            if condition == 'clean':
                x, q = (clean, qclean)
            else:
                kind, level = condition.rsplit('_', 1)
                a, nn, cc = corrupt(images, n, c, kind, int(level), which)
                x, q = features(a, nn, cc)
            cache[condition] = (np.clip((x - center) / scale, -12, 12).astype(np.float32), np.clip((q - qc) / qs, -12, 12).astype(np.float32))
        x0, q0 = cache['clean']
        aug = np.array([rng.integers(1, len(CONDITIONS)) for _ in tr])
        xa = np.stack([cache[CONDITIONS[j]][0][i] for i, j in zip(tr, aug)])
        qa = np.stack([cache[CONDITIONS[j]][1][i] for i, j in zip(tr, aug)])
        flat = lambda x, q: np.concatenate([x.reshape(len(x), -1), q.reshape(len(q), -1)], 1)
        for name in NAMES:
            t = time.perf_counter()
            neural = name not in ['RF', 'boosting', 'RF_aug', 'boosting_aug']
            if not neural:
                trainx = flat(x0[tr], q0[tr])
                target = y[tr]
                ww = weights
                if name.endswith('_aug'):
                    trainx = np.r_[trainx, flat(xa, qa)]
                    target = np.tile(target, 2)
                    ww = np.tile(ww, 2)
                model = RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=3, random_state=seed, n_jobs=1) if name.startswith('RF') else HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=7, l2_regularization=1, random_state=seed)
                model.fit(trainx, target, sample_weight=ww)

                def predict(x, q):
                    return (model.predict_proba(flat(x, q))[:, 1], np.ones((len(x), 2)) * 0.5)
            else:
                torch.manual_seed(seed)
                model = Model(name)
                opt = torch.optim.Adam(model.parameters(), lr=0.003)
                tx = torch.tensor(x0[tr])
                tq = torch.tensor(q0[tr])
                ax = torch.tensor(xa)
                aq = torch.tensor(qa)
                ty = torch.tensor(y[tr], dtype=torch.float32)
                tw = torch.tensor(weights, dtype=torch.float32)
                augmented = name.endswith('_aug') or name.startswith('RGME')
                for epoch in range(30):
                    opt.zero_grad()
                    logit, a = model(tx, tq)
                    loss = (torch.nn.functional.binary_cross_entropy_with_logits(logit, ty, reduction='none') * tw).mean()
                    stability = torch.tensor(0.0)
                    if augmented:
                        alt, _ = model(ax, aq)
                        loss = 0.5 * (loss + (torch.nn.functional.binary_cross_entropy_with_logits(alt, ty, reduction='none') * tw).mean())
                        if name == 'RGME':
                            stability = ((torch.sigmoid(logit) - torch.sigmoid(alt)) ** 2 * tw).mean()
                            loss += 0.5 * stability
                    loss.backward()
                    opt.step()
                histories.append(dict(seed=seed, method=name, loss=float(loss.detach()), stability=float(stability.detach()), parameters=sum((p.numel() for p in model.parameters()))))
                model.eval()

                def predict(x, q):
                    with torch.no_grad():
                        z, a = model(torch.tensor(x), torch.tensor(q))
                        return (torch.sigmoid(z).numpy(), a.numpy())
            yield (seed, name, model, center, scale, qc, qs)
