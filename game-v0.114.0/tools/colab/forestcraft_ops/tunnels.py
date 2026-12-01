import fcntl,json,os,signal,socket,subprocess,sys,time
from pathlib import Path
from direct_routing import direct_data_only,direct_has_slot,workstation_data_allowed
cache=Path(__file__).resolve().parent
extra=sys.argv[1] if len(sys.argv)>1 else ''
control_only=len(sys.argv)>2 and sys.argv[2]=='control-only'
lock=(cache/('tunnels'+extra+'.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
control=cache/('tunnel_status'+extra+'.json')
cfgfile=cache/'ports.json'
if cfgfile.exists():
    ports=json.loads(cfgfile.read_text())
else:
    with socket.socket() as s:
        s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    ports={'learner':47321,'local':port,'collector':47321};cfgfile.write_text(json.dumps(ports))
cli=str(Path.home()/'.local/bin/colab'); sessions=['sv-elf','sv-elf-cpu']
specs=[['-L',f"127.0.0.1:{ports['local']}:127.0.0.1:{ports['learner']}"],
       ['-R',f"127.0.0.1:{ports['collector']}:127.0.0.1:{ports.get('relay', ports['local'])}"]]
if extra:
    sessions=[extra];specs=[[] if control_only else specs[1]]
    override=cache/("collector-upstream-"+extra+".json")
    if not control_only and override.is_file():
        upstream=json.loads(override.read_text())
        assert upstream["session"]==extra and 0<int(upstream["local_port"])<65536
        guest_port=int(upstream.get("guest_port",ports["collector"]))
        assert 0<guest_port<65536
        specs=[["-R",f"127.0.0.1:{guest_port}:127.0.0.1:{int(upstream['local_port'])}"]]
stopping=False
def stop(*args):
    global stopping
    stopping=True
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
procs={}
try:
    while not stopping:
        missing=[i for i in range(len(sessions)) if i not in procs or procs[i].poll() is not None]
        if missing:
            try:
                res=subprocess.run([cli,'--auth=adc','sessions'],capture_output=True,text=True,timeout=35,
                                   env=dict(os.environ,COLAB_CLI_REQUEST_TIMEOUT='25'))
            except subprocess.TimeoutExpired:
                res=None
            for i in missing:
                name=sessions[i]
                if not res or res.returncode or '['+name+']' not in res.stdout:continue
                # The TPU's training stream belongs to the G4. While the provider
                # slot is free, this SSH master carries management commands only.
                data_only=bool(extra) and direct_data_only(cache,name)
                if data_only and direct_has_slot(cache,name):continue
                forwarding=specs[i] if workstation_data_allowed(cache) and not data_only else []
                host_alias='forestcraft-'+name
                generation=cache/('host-generation-'+name+'.json')
                if generation.is_file():
                    stamp=json.loads(generation.read_text())
                    assert stamp['session']==name and len(stamp['endpoint_sha'])==64
                    host_alias+='-'+stamp['endpoint_sha'][:16]
                with (cache/f'tunnel-{name}.log').open('ab') as log:
                    procs[i]=subprocess.Popen(['ssh','-NT','-o','BatchMode=yes','-o','ExitOnForwardFailure=yes',
                        '-o','ControlMaster=yes','-o',f'ControlPath={cache}/{name}.sock','-o','ConnectTimeout=25','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3',
                        '-o',f'HostKeyAlias={host_alias}','-o',f'UserKnownHostsFile={cache}/tunnel_hosts',
                        '-o','StrictHostKeyChecking=accept-new',
                        '-o',f'ProxyCommand={cli} --auth=adc ssh -s {name} --proxy-mode'+(' --colab-internal-mode cmd' if control_only else ''),
                        *forwarding,'root@colab-runtime'],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=log,
                        env=dict(os.environ,COLAB_CLI_REQUEST_TIMEOUT='30'))
        status=dict(time=time.time(),processes={sessions[i]:dict(pid=p.pid,code=p.poll()) for i,p in procs.items()})
        tmp=control.with_suffix('.tmp');tmp.write_text(json.dumps(status));tmp.replace(control)
        for _ in range(10):
            if stopping:break
            time.sleep(1)
finally:
    for p in procs.values():
        if p.poll() is None:p.terminate()
    for p in procs.values():p.wait()
