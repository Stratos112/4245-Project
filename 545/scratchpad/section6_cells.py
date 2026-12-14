# Section 6, code cells. One block per notebook code cell, split by the "# %% [CELL n]" markers.
# Paste order: CELLs 1-3 into 6.1 (training loop), CELLs 4-6 into 6.2 (checkpointing).
# Needs from earlier: torch, device, time, Path, plt, CTC, train_ds, val_ds, collate, ctc_model, ce_model, ce_loss, feat_mean, feat_std.
# Everything runs from the notebook's working directory (545/); checkpoints go in 545/checkpoints/.


# %% [CELL 1]  6.1  Settings
# Graves et al. 2006: "online gradient descent (weight updates after every training example), using a learning rate of 1e-4 and a
# momentum of 0.9" for CTC; the comparison network used a learning rate of 1e-5. Early stopping on the validation set.
if device == 'cpu':
    torch.set_num_threads(4)      # machine-specific: on a 12-core CPU, 12 threads ran ~30x slower than 4. Adjust for yours
torch.manual_seed(545)

BATCH_SIZE = 16                   # the paper updates after every example (batch size 1); see the notes
MOMENTUM   = 0.9
LR         = {'ctc': 1e-4, 'ce': 1e-5}
MAX_EPOCHS, PATIENCE = 100, 10    # stop when validation loss hasn't improved for PATIENCE epochs
USE_OWN_CTC = False               # True trains with the CTC() from section 2 (same loss, about 4x slower per step)

train_loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  collate_fn=collate)
val_loader   = torch.utils.data.DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)
print(f"{len(train_loader)} training batches of {BATCH_SIZE}, {len(val_loader)} validation batches")


# %% [CELL 2]  6.1  The two objectives, and a validation pass
# Both are "per utterance" numbers, averaged over the utterances in the batch, so they are on the same scale and comparable across epochs.
def ctc_objective(model, b):
    """-log P(phone sequence | audio), per utterance, averaged over the batch"""
    log_probs = model(b['x'].to(device), b['in_lengths']).log_softmax(-1).permute(1, 0, 2)          # (T, B, V)
    if USE_OWN_CTC:
        return CTC(log_probs, b['targets'], b['in_lengths'], b['tar_lengths']).mean()
    return torch.nn.functional.ctc_loss(log_probs, b['targets'].to(device), b['in_lengths'].to(device),
                                        b['tar_lengths'].to(device), blank=0, reduction='none').mean()

def ce_objective(model, b):
    """cross entropy summed over each utterance's frames, averaged over the batch (ce_loss from 5.2 is the mean over frames)"""
    frame_ids = b['frame_ids'].to(device)
    return ce_loss(model(b['x'].to(device), b['in_lengths']), frame_ids) * (frame_ids >= 0).sum() / len(b['utts'])

@torch.no_grad()
def evaluate(model, objective, loader):
    model.eval()                                                                   # no input noise
    return sum(objective(model, b).item() * len(b['utts']) for b in loader) / len(loader.dataset)


# %% [CELL 3]  6.1  The training loop, with early stopping
import copy

def train(model, objective, lr, max_epochs=MAX_EPOCHS, patience=PATIENCE, on_best=None):
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM)
    history, best, best_epoch, best_state = [], float('inf'), 0, None
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()                                                              # input noise on
        total = 0.0
        for b in train_loader:
            loss = objective(model, b)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b['utts'])
        train_loss, val_loss = total / len(train_loader.dataset), evaluate(model, objective, val_loader)
        history.append(dict(epoch=epoch, train=train_loss, val=val_loss))

        improved = val_loss < best
        if improved:
            best, best_epoch, best_state = val_loss, epoch, copy.deepcopy(model.state_dict())
            if on_best: on_best(model, history)                                    # lets 6.2 write it to disk right away
        print(f"epoch {epoch:3d}   train {train_loss:9.2f}   val {val_loss:9.2f} {'  <- best' if improved else ''}   ({time.time() - t0:.0f}s)")
        if epoch - best_epoch >= patience:
            print(f"no improvement for {patience} epochs: stopping, best was epoch {best_epoch}")
            break
    return history, best_state


# %% [CELL 4]  6.2  Saving and loading
CKPT_DIR = Path('checkpoints'); CKPT_DIR.mkdir(exist_ok=True)

def save_checkpoint(path, model, history):
    # the feature statistics travel with the weights: audio fed to this model later must be normalised the same way
    torch.save(dict(model=model.state_dict(), history=history, feat_mean=feat_mean, feat_std=feat_std), path)

def load_checkpoint(path, model):
    ck = torch.load(path, map_location=device)
    model.load_state_dict(ck['model'])
    return ck

RETRAIN = True                    # False: reuse the checkpoint on disk if there is one (a rerun of the notebook then takes seconds)

def fit_or_load(model, objective, lr, name):
    path = CKPT_DIR / f'{name}_best.pt'
    if RETRAIN or not path.exists():
        history, best_state = train(model, objective, lr, on_best=lambda m, h: save_checkpoint(path, m, h))    # saves every time validation improves
        model.load_state_dict(best_state)
        save_checkpoint(path, model, history)                                      # final file: the best weights plus the whole history
    ck = load_checkpoint(path, model)
    best = min(ck['history'], key=lambda r: r['val'])
    print(f"{name}: best epoch {best['epoch']} of {len(ck['history'])}, validation loss {best['val']:.2f}")
    return ck['history']


# %% [CELL 5]  6.2  Train the CTC model
ctc_history = fit_or_load(ctc_model, ctc_objective, LR['ctc'], 'ctc')


# %% [CELL 6]  6.2  Train the cross-entropy baseline, and look at both curves
ce_history = fit_or_load(ce_model, ce_objective, LR['ce'], 'ce')

fig, axes = plt.subplots(1, 2, figsize=(11, 3), constrained_layout=True)
for ax, hist, title in zip(axes, (ctc_history, ce_history), ('CTC', 'Cross entropy')):
    ax.plot([r['epoch'] for r in hist], [r['train'] for r in hist], color='#9ec3e6', label='train')
    ax.plot([r['epoch'] for r in hist], [r['val'] for r in hist], color='#1f5fa8', label='validation')
    ax.set_title(title, loc='left', fontsize=11); ax.set_xlabel('epoch'); ax.set_ylabel('loss per utterance'); ax.legend(frameon=False)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
plt.show()


# %% [CELL 7]  6.3  Read the saved checkpoints back in and plot the curves
# Needs: ctc_model, ce_model, load_checkpoint (cell 4). Does not retrain, so it works on a machine that only has checkpoints/.
ckpts = {name: load_checkpoint(CKPT_DIR / f'{name}_best.pt', model) for name, model in (('ctc', ctc_model), ('ce', ce_model))}
ctc_model.eval(); ce_model.eval()                     # the weights loaded above are each run's best epoch

fig, axes = plt.subplots(1, 2, figsize=(11, 3), constrained_layout=True)
for ax, (name, ck), title in zip(axes, ckpts.items(), ('CTC', 'Cross entropy')):
    hist = ck['history']
    epochs = [r['epoch'] for r in hist]
    ax.plot(epochs, [r['train'] for r in hist], color='#9ec3e6', label='train')
    ax.plot(epochs, [r['val'] for r in hist], color='#1f5fa8', label='validation')
    best = min(hist, key=lambda r: r['val'])
    ax.plot(best['epoch'], best['val'], 'o', color='#1f5fa8', label=f"best: epoch {best['epoch']}, {best['val']:.1f}")
    ax.set_title(title, loc='left', fontsize=11); ax.set_xlabel('epoch'); ax.set_ylabel('loss per utterance'); ax.legend(frameon=False)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    print(f"{name}: {len(hist)} epochs trained, best validation loss {best['val']:.2f} at epoch {best['epoch']}")
plt.show()
