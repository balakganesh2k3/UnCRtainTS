p = 'src/model_utils.py'
t = open(p).read()
if 'Renamed' in t:
    print('already patched')
else:
    old = '    pretrained_dict = torch.load(config.trained_checkp, map_location=config.device)["state_dict_G"]\n'
    assert t.count(old) == 1, 'anchor 1 not found'
    new = old + '''    import re
    def _rename(k):
        m = re.match(r'^(in_block|out_block)(\\d+)\\.(.*)$', k)
        return f'{m.group(1)}.{int(m.group(2))-1}.{m.group(3)}' if m else k
    n_renamed = sum(1 for k in pretrained_dict if _rename(k) != k)
    pretrained_dict = {_rename(k): v for k, v in pretrained_dict.items()}
    print(f'Renamed {n_renamed} pretrained keys to the current block naming')
'''
    t = t.replace(old, new)
    old2 = "        pretrained_dict = {k:v for k,v in pretrained_dict.items() if k in model_dict and v.size() == model_dict[k].size()}\n"
    assert t.count(old2) == 1, 'anchor 2 not found'
    new2 = old2 + "        print('Model layers WITHOUT pretrained weights:', [k for k in model_dict if k not in pretrained_dict])\n"
    t = t.replace(old2, new2)
    open(p, 'w').write(t); print('patched src/model_utils.py')
