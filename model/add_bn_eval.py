"""Adds a --bn_eval flag. Run once from UnCRtainTS/model:  python add_bn_eval.py
With --bn_eval, all BatchNorm layers stay in eval mode during training, so the pretrained running
statistics are kept (important with batch size 1)."""
import re
p = 'parse_args.py'; t = open(p).read()
if 'bn_eval' not in t:
    anchor = '    parser.add_argument("--separate_out"'
    assert anchor in t
    t = t.replace(anchor, '    parser.add_argument("--bn_eval", dest="bn_eval", action="store_true", help="keep BatchNorm layers in eval mode during training (keeps pretrained statistics)")\n' + anchor, 1)
    open(p, 'w').write(t); print('parse_args.py patched')
else: print('parse_args.py already patched')

p = 'train_reconstruct.py'; t = open(p).read()
if 'bn_eval' not in t:
    old = "        model.netG.train()\n"
    assert t.count(old) == 1, 'expected exactly one model.netG.train() line'
    new = old + ("        if getattr(config, 'bn_eval', False):\n"
                 "            for m in model.netG.modules():\n"
                 "                if isinstance(m, torch.nn.modules.batchnorm._BatchNorm): m.eval()\n")
    t = t.replace(old, new); open(p, 'w').write(t); print('train_reconstruct.py patched')
else: print('train_reconstruct.py already patched')