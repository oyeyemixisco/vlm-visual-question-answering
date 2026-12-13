"""Offline pipeline smoke test. Drawings and random predictions are not model results."""
import random
import subprocess
import sys
from pathlib import Path
from PIL import Image, ImageDraw


def main():
    root = Path('data/demo/raw')
    rng = random.Random(42)
    for cls in ('fish', 'jellyfish', 'starfish', 'crab'):
        folder = root / cls
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(20):
            im = Image.new('RGB', (160, 120), (rng.randrange(10, 40), rng.randrange(65, 110), rng.randrange(100, 160)))
            d = ImageDraw.Draw(im)
            x, y = rng.randrange(45, 115), rng.randrange(35, 85)
            c = (rng.randrange(150, 255), rng.randrange(130, 255), 80)
            if cls == 'fish':
                d.ellipse((x-25,y-12,x+20,y+12), fill=c)
                d.polygon([(x-20,y),(x-40,y-15),(x-40,y+15)], fill=c)
            elif cls == 'jellyfish':
                d.pieslice((x-20,y-25,x+20,y+15),180,360,fill=c)
                for j in range(-15,16,10): d.line((x+j,y-5,x+j,y+28),fill=c,width=3)
            elif cls == 'starfish':
                import math
                pts = [(x+((25 if j%2==0 else 10)*math.cos(j*math.pi/5)),y+((25 if j%2==0 else 10)*math.sin(j*math.pi/5))) for j in range(10)]
                d.polygon(pts,fill=c)
            else:
                d.ellipse((x-20,y-10,x+20,y+10),fill=c)
                for j in (-1,1):
                    for k in range(3): d.line((x+15*j,y+k*3,x+30*j,y+15+k*3),fill=c,width=3)
            im.save(folder/f'{i:03}.png')
    subprocess.run([sys.executable,'make_questions.py','--data',str(root),'--out_dir','data/demo','--n_train','48','--n_test','32','--seed','42'],check=True)
    subprocess.run([sys.executable,'evaluate.py','--questions','data/demo/test.jsonl','--dry_run','--out','results/demo_random.json'],check=True)
    subprocess.run([sys.executable,'summarize.py'],check=True)


if __name__ == '__main__':
    main()
