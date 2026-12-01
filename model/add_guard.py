p = 'parse_args.py'; t = open(p).read()
if 'skip_nonfinite' not in t:
    a = '    parser.add_argument("--separate_out"'
    assert a in t
    t = t.replace(a, '    parser.add_argument("--skip_nonfinite", dest="skip_nonfinite", action="store_true", help="skip optimiser steps with non-finite loss or gradient (counted)")\n'
                     '    parser.add_argument("--max_nonfinite", default=50, type=int, help="stop with DIVERGED after this many non-finite steps")\n' + a, 1)
    open(p, 'w').write(t); print('parse_args.py patched')
else: print('parse_args.py already patched')

p = 'src/backbones/base_model.py'; t = open(p).read()
if 'n_nonfinite' not in t:
    a = "        self.optimizer_G.step()\n"
    assert t.count(a) == 1, 'optimizer step anchor not found'
    new = '''        finite = bool(torch.isfinite(self.loss_G.detach())) and bool(torch.isfinite(self.grad_norm))
        self.n_steps = getattr(self, 'n_steps', 0) + 1
        self.n_nonfinite = getattr(self, 'n_nonfinite', 0) + (0 if finite else 1)
        if self.n_steps % 25 == 0:
            print(f'[step {self.n_steps}] loss {self.loss_G.item():.4g} grad_norm {float(self.grad_norm):.4g} non-finite so far {self.n_nonfinite}', flush=True)
        if finite or not getattr(self.config, 'skip_nonfinite', False):
            self.optimizer_G.step()
        else:
            self.optimizer_G.zero_grad(set_to_none=True)
            print(f'WARNING: non-finite loss/gradient at step {self.n_steps}, optimiser step skipped ({self.n_nonfinite} so far)', flush=True)
        if self.n_nonfinite > getattr(self.config, 'max_nonfinite', 50):
            raise RuntimeError(f'DIVERGED: {self.n_nonfinite} non-finite steps')
'''
    t = t.replace(a, new); open(p, 'w').write(t); print('base_model.py patched')
else: print('base_model.py already patched')

p = 'train_reconstruct.py'; t = open(p).read()
if 'posinf=1e6' not in t:
    a = "    avg_var     = torch.mean(var, dim=2, keepdim=True)"
    assert t.count(a) == 1, 'logging anchor not found'
    i = t.index(a); j = t.index('\n', i)
    t = t[:j+1] + "    avg_var     = torch.nan_to_num(avg_var, nan=0.0, posinf=1e6, neginf=0.0)  # logging only: NaN must not crash TensorBoard\n" + t[j+1:]
    open(p, 'w').write(t); print('train_reconstruct.py patched')
else: print('train_reconstruct.py already patched')
