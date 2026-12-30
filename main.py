"""Dimensionamiento y evaluación de UAV-BS para comunicaciones de emergencia."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys

ROOT = Path(__file__).resolve().parent


def ejecutar(modulo, *args, env=None):
    subprocess.run([sys.executable, '-m', modulo, *map(str, args)], cwd=ROOT,
                   env={**os.environ, 'PYTHONUTF8':'1', 'MPLBACKEND':'Agg', 'OPENBLAS_NUM_THREADS':'1',
                        'OMP_NUM_THREADS':'1', **(env or {})}, check=True)


def evaluar(dest, workers):
    dest.mkdir(parents=True, exist_ok=False)
    camp, spatial, loss = (dest / x for x in ('campana', 'espacial', 'perdidas'))
    for folder in (camp, spatial, loss): folder.mkdir()
    env = {'TFM_CAMPAIGN_OUT':str(camp), 'TFM_SPATIAL_OUT':str(spatial),
           'TFM_LOSS_OUT':str(loss), 'TFM_REPRO_OUT':str(dest)}
    manifest=json.loads((ROOT/'procedencia.json').read_text(encoding='utf-8'))['datos']
    for rel, digest in manifest.items():
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Dato de entrada modificado: {rel}')
    def run(mod,*args,folder=None):
        ejecutar('tfm_uavbs.'+mod,*args,env={**env, **({'TFM_EXP_OUT':str(folder)} if folder else {})})
    jobs=[]
    for seed in (2,7,19):
        for sep,k,variant in ((1000,1,False),(2000,1,False),(2000,2,False),(1000,1,True)):
            opts=['--seed',seed,'--k',k,'--separation',sep]
            if k==2: opts+=['--stop-ideal']
            if variant: opts+=['--registration-variant']
            if variant and seed == 19: opts += ['--maxiter', 50]  # Presupuesto del ensayo original
            jobs.append(('busqueda_espacial',opts,spatial))
        for k in (1,2): jobs.append(('busqueda_perdidas',['--seed',seed,'--k',k],loss))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(run,'ejecutar_campana','--modo','completo','--salida',camp)]
        futures += [pool.submit(run,mod,*args,folder=folder) for mod,args,folder in jobs]
        for future in futures: future.result()
        futures=[pool.submit(run,mod,folder=spatial) for mod in ('altura_ue','separacion_2km','malla_registro')]
        futures += [pool.submit(run,mod,folder=loss) for mod in ('perdidas_fijas','centroide_perdidas','centroides_perdidas')]
        for future in futures: future.result()
    run('reproducir')
    run('malla_altura_70',dest/'datos_derivados')
    shutil.copy2(camp/'ortofoto_sector_usuarios.png',dest/'Figuras'/'ortofoto_sector_usuarios.png')
    ejecutar('pytest','-q','tests',env=env)
    print('Evaluación completa:',dest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--modo',choices=['completo','escenario','pruebas'],default='completo')
    p.add_argument('--config',type=Path,default=ROOT/'configuracion.json')
    p.add_argument('--salida',type=Path)
    p.add_argument('--procesos',type=int,default=1,help='Búsquedas independientes simultáneas')
    a=p.parse_args()
    if a.procesos<1: p.error('--procesos debe ser positivo')
    if a.modo=='pruebas':
        ejecutar('pytest','-q','tests');return
    dest=a.salida.resolve() if a.salida else ROOT/'salidas'/f'{a.modo}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    if a.modo=='escenario':
        from tfm_uavbs.escenario import run
        run(a.config,dest)
    else: evaluar(dest,a.procesos)

if __name__=='__main__': main()
