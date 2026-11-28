import sportsdataverse
print('sportsdataverse version', getattr(sportsdataverse, '__version__', 'unknown'))
attrs = [a for a in dir(sportsdataverse) if 'wnba' in a.lower()]
print('attrs count', len(attrs))
print(attrs[:100])
for name in attrs[:20]:
    obj = getattr(sportsdataverse, name)
    print(name, type(obj))
