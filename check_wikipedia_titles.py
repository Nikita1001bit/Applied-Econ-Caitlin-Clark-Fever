import requests
players = ['Caitlin Clark','Aliyah Boston','Kelsey Mitchell','Angel Reese','Aja Wilson','Sabrina Ionescu','Breanna Stewart']
headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
for p in players:
    q = p.replace(' ', '_')
    url = 'https://en.wikipedia.org/w/api.php'
    params = {'action':'query','titles':q,'prop':'info','format':'json','inprop':'url'}
    r = requests.get(url, params=params, headers=headers, timeout=30)
    print('status', r.status_code)
    print('PLAYER', p)
    print(r.text[:200])
    try:
        data = r.json()
        print(data)
    except Exception as e:
        print('JSON ERROR', type(e), e)
    print('---')
