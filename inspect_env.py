import sys, pkgutil
print(sys.executable)
print(sys.path)
mods = [m.name for m in pkgutil.iter_modules()]
print('sportsdataverse' in mods)
print([m for m in mods if 'sport' in m.lower()][:20])
try:
    import sportsdataverse
    print('import ok', sportsdataverse)
except Exception as e:
    print('import failed', type(e), e)
