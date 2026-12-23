import os,sys; os.environ['SDL_VIDEODRIVER']='dummy'; sys.path.insert(0,'C:/ClaudeCode/beamng-ai-physics')
import warnings; warnings.simplefilter('error',RuntimeWarning)
import numpy as np, pygame, viewer
K=pygame; keys={40:K.K_f,60:K.K_EQUALS,80:K.K_MINUS,100:K.K_SPACE,110:K.K_SPACE,130:K.K_f,900:K.K_n,960:K.K_r}
n=[0]; real=viewer.make_env; envs=[]
def mk(*a): e=real(*a); envs.append(e); return e
viewer.make_env=mk
class C:
    def tick(s,f):
        n[0]+=1; e=envs[-1]
        if n[0] in keys: pygame.event.post(pygame.event.Event(pygame.KEYDOWN,key=keys[n[0]]))
        if n[0]==300: pygame.image.save(pygame.display.get_surface(),OUT)
        if n[0]==1000: e.car.vx[:]=-20.; e.car.r[:]=1
        if n[0]==1100: pygame.event.post(pygame.event.Event(pygame.QUIT))
OUT=sys.argv[1]; pygame.time.Clock=C; sys.argv=['viewer.py']+sys.argv[2:]; viewer.main(); print('ok',sys.argv[1:],'frames',n[0],'envs',len(envs),'lap',envs[0].last_lap_time)
