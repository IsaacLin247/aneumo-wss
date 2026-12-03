"""Local presentation server. Fresh predictions execute serially in a subprocess."""
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse
import argparse, json, os, subprocess, threading, time, uuid, webbrowser
import numpy as np
from build_assets import field_data, CASES

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PYTHON=ROOT/'.venv-abgatr/bin/python'
JOBS={};LOCK=threading.Lock();ACTIVE=None

def infer(job_id,case):
    global ACTIVE
    path=HERE/'output'/f'live_{job_id}.npz';log=path.with_suffix('.log')
    try:
        with LOCK:JOBS[job_id].update(phase='Loading the model',status='running')
        env={**os.environ,'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'}
        # Fresh process per forward pass releases model memory after completion.
        with log.open('w') as stream:
            process=subprocess.Popen([str(PYTHON),str(HERE/'inference.py'),'--case',case,'--output',str(path)],cwd=ROOT,stdout=subprocess.PIPE,stderr=stream,text=True,env=env)
            timer=threading.Timer(180,process.kill);timer.start()
            try:
                for line in process.stdout:
                    stream.write(line);stream.flush()
                    try:message=json.loads(line)
                    except json.JSONDecodeError:continue
                    if 'phase' in message:
                        with LOCK:JOBS[job_id]['phase']=message['phase']
                code=process.wait()
            finally:timer.cancel()
        if code!=0:raise RuntimeError('The model process stopped; see the local output log')
        with LOCK:JOBS[job_id]['phase']='Preparing the new field for display'
        with np.load(path,allow_pickle=False) as f:velocity=f['velocity'].copy()
        field=field_data(case,velocity);meta=json.loads(path.with_suffix('.json').read_text())
        with LOCK:JOBS[job_id].update(status='complete',phase='Complete',field=field,meta=meta)
    except Exception as exc:
        with LOCK:JOBS[job_id].update(status='failed',phase='Stopped',error=str(exc))
    finally:
        with LOCK:ACTIVE=None

class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(HERE/'web'),**kwargs)
    def log_message(self,*args):pass
    def send_json(self,value,status=200):
        data=json.dumps(value,separators=(',',':'),allow_nan=False).encode()
        self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
    def do_GET(self):
        path=urlparse(self.path).path
        if path=='/api/status':return self.send_json({'available':PYTHON.exists(),'device':'CPU','cases':CASES})
        if path.startswith('/api/jobs/'):
            with LOCK:job=JOBS.get(path.rsplit('/',1)[-1]);value=dict(job) if job else None
            return self.send_json(value if value else {'error':'Unknown inference job'},200 if value else 404)
        if path.startswith('/api/'):return self.send_json({'error':'Unknown endpoint'},404)
        return super().do_GET()
    def do_POST(self):
        global ACTIVE
        if self.path!='/api/predict':return self.send_json({'error':'Unknown endpoint'},404)
        # Do not accept requests to trigger compute from unrelated browser sites.
        origin=self.headers.get('Origin');allowed={f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'}
        if origin and origin not in allowed:return self.send_json({'error':'Local origin required'},403)
        if not self.headers.get('Content-Type','').startswith('application/json'):return self.send_json({'error':'JSON request required'},415)
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=1024:raise ValueError()
            value=json.loads(self.rfile.read(length));case=value['case']
            if not isinstance(case,str) or case not in CASES:raise ValueError()
        except (ValueError,KeyError,TypeError):return self.send_json({'error':'Choose one of the three demonstration cases'},400)
        with LOCK:
            if ACTIVE:return self.send_json({'error':'A prediction is already running'},409)
            job_id=uuid.uuid4().hex;ACTIVE=job_id;JOBS[job_id]={'id':job_id,'case':case,'status':'queued','phase':'Queued'}
        threading.Thread(target=infer,args=(job_id,case),daemon=True).start()
        return self.send_json({'id':job_id},202)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--port',type=int,default=8765);ap.add_argument('--open',action='store_true');args=ap.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    url=f'http://127.0.0.1:{args.port}';print(f'Aneumo demonstration: {url}',flush=True)
    if args.open:threading.Timer(.5,lambda:webbrowser.open(url)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
