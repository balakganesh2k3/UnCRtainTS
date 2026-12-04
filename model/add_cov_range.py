p = 'test_reconstruct.py'; t = open(p).read()
if 'min_cov=config.min_cov' not in t:
    a = "import_data_path=imported_path, sampler='fixed',"
    assert t.count(a) == 1, 'anchor not found'
    t = t.replace(a, "import_data_path=imported_path, sampler='fixed', min_cov=config.min_cov, max_cov=config.max_cov,")
    open(p, 'w').write(t); print('test_reconstruct.py patched')
else: print('already patched')
