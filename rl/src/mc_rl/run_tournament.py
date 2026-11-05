import argparse,json
from mc_rl.tournament import collect
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--ports',default='8899,8900,8901,8902');p.add_argument('--steps',type=int,default=1200);p.add_argument('--out',default='runs/tournament')
 a=p.parse_args();ports=[int(x) for x in a.ports.split(',')]
 print(json.dumps(collect(ports,a.steps,a.out),indent=2))
