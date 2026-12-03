import os, json, hmac, math, warnings
from collections import defaultdict
from http.server import BaseHTTPRequestHandler
from datetime import datetime
import requests
from statsmodels.tsa.arima.model import ARIMA

MODEL = 'arima-1-0-0-v1'
ACTIVE = {'counting','shapes','colors','alphabet','matching','memory'}

def request(method, table, params=None, data=None, prefer=None):
    key = os.environ['SUPABASE_SERVICE_ROLE_KEY']
    headers = {'apikey': key, 'Authorization': 'Bearer '+key, 'Content-Type':'application/json'}
    if prefer: headers['Prefer'] = prefer
    r = requests.request(method, os.environ['SUPABASE_URL'].rstrip('/')+'/rest/v1/'+table, headers=headers, params=params, json=data, timeout=20)
    r.raise_for_status()
    return r.json() if r.content else None

def rows(table, **params):
    result=[]
    for offset in range(0, 100000, 500):
        page=request('GET',table,{**params,'limit':500,'offset':offset})
        result.extend(page)
        if len(page)<500: return result
    raise RuntimeError('Pagination limit exceeded')

def timestamp(s):
    return datetime.fromisoformat(s.replace('Z','+00:00'))

def predict(scores, maximum):
    if len(set(scores)) == 1: return float(scores[-1])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fit=ARIMA(scores,order=(1,0,0)).fit()
    if not fit.mle_retvals.get('converged',False): raise ValueError('Model did not converge')
    value=float(fit.forecast(steps=1)[0])
    if not math.isfinite(value): raise ValueError('Invalid forecast')
    return round(max(0,min(maximum,value)),2)

def run():
    minimum=max(10,int(os.getenv('MIN_TRAINING_SESSIONS','20')))
    levels={r['level_id']:r for r in rows('game_levels',select='level_id,game_id,fixed_max_score',order='level_id') if r['game_id'] in ACTIVE and r['fixed_max_score']}
    groups=defaultdict(list)
    for s in rows('game_sessions',select='session_id,player_id,level_id,actual_score,max_score,started_at,ended_at',status='in.(completed,failed)',order='ended_at.asc,session_id.asc'):
        level=levels.get(s['level_id'])
        if level and s['max_score']==level['fixed_max_score'] and 0<=s['actual_score']<=s['max_score']:
            groups[(s['player_id'],s['level_id'])].append(s)
    existing=rows('score_forecasts',select='forecast_id,player_id,level_id,source_session_id,actual_session_id,generated_at,model_version',order='forecast_id')
    keys={(f['player_id'],f['level_id'],f['source_session_id'],f['model_version']) for f in existing}
    validated=created=waiting=failed=0
    for f in existing:
        if f['actual_session_id'] or f['model_version']!=MODEL: continue
        group=groups.get((f['player_id'],f['level_id']),[])
        source=next((s for s in group if s['session_id']==f['source_session_id']),None)
        if not source: continue
        eligible=[s for s in group if timestamp(s['started_at'])>=timestamp(f['generated_at']) and timestamp(s['ended_at'])>timestamp(source['ended_at'])]
        if eligible:
            request('PATCH','score_forecasts',{'forecast_id':'eq.'+f['forecast_id'],'actual_session_id':'is.null'},{'actual_session_id':eligible[0]['session_id']})
            validated+=1
    for (player,level), group in groups.items():
        if len(group)<minimum: waiting+=1; continue
        latest=group[-1]
        if (player,level,latest['session_id'],MODEL) in keys: continue
        scores=[s['actual_score'] for s in group[-100:]]
        try: value=predict(scores,levels[level]['fixed_max_score'])
        except (ValueError,ArithmeticError,RuntimeError): failed+=1; continue
        request('POST','score_forecasts',{'on_conflict':'player_id,level_id,source_session_id,model_version'}, {'player_id':player,'level_id':level,'source_session_id':latest['session_id'],'predicted_score':value,'model_version':MODEL,'training_count':len(scores)},'resolution=ignore-duplicates,return=minimal')
        created+=1
    return {'created':created,'validated':validated,'waiting_groups':waiting,'model_failures':failed,'minimum_sessions':minimum}

class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        secret=os.getenv('CRON_SECRET','')
        if not secret or not hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+secret): return self.reply(401,{'error':'Unauthorized'})
        try: self.reply(200,run())
        except Exception as e:
            print('Forecast job failed:',type(e).__name__)
            self.reply(500,{'error':'Forecast job failed; check deployment logs'})
    def reply(self,status,body):
        self.send_response(status); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(json.dumps(body).encode())
