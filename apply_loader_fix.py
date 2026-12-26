p='data/dataLoader.py'; t=open(p).read()
old="if perc >= self.min_cov and perc <= self.max_cov][:self.n_input_t]"
new="if perc >= self.min_cov and perc <= self.max_cov and pdx != cloudless_idx][:self.n_input_t]"
assert t.count(old)==1, f"pattern found {t.count(old)} times (already patched?)"
open(p,'w').write(t.replace(old,new)); print("patched")
