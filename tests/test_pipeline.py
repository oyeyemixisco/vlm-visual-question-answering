import json
import subprocess
import sys
from pathlib import Path
import pytest
from PIL import Image
from common import parse_answer, build_prompt, load_image, load_questions, write_jsonl


def test_parse():
    assert parse_answer('B.', 4) == 'B'
    assert parse_answer('Answer: (c)', 4) == 'C'
    assert parse_answer('A fish is visible', 4) is None
    assert parse_answer('E', 4) is None
    assert parse_answer('A or B', 4) is None


def test_prompt():
    assert 'B. crab' in build_prompt('What is it?', ['fish','crab'])


@pytest.mark.parametrize('mode', ['none','gray_world','clahe','both'])
def test_image(tmp_path, mode):
    f = tmp_path/'im.png'
    Image.new('RGB',(800,400),(12,90,120)).save(f)
    assert load_image(f, mode).size == (448,224)


def test_invalid_manifest(tmp_path):
    f = tmp_path/'q.jsonl'
    write_jsonl(f,[{'image':'missing.png','question':'What?','label':'fish','options':['fish','crab'],'answer':'H'}])
    with pytest.raises(ValueError): load_questions(f)


def test_split_and_evaluate(tmp_path):
    root = tmp_path/'raw'
    for c in range(4):
        d=root/str(c); d.mkdir(parents=True)
        for i in range(5): Image.new('RGB',(16,16),(c*40,i*40,90)).save(d/f'{i}.png')
        Image.new('RGB',(16,16),(c*40,0,90)).save(d/'duplicate.png')
        (d/'._broken.png').write_text('metadata')
    dest=tmp_path/'questions'
    subprocess.run([sys.executable,'make_questions.py','--data',str(root),'--out_dir',str(dest),'--n_train','8','--n_test','8'],check=True)
    train,test=map(load_questions,[dest/'train.jsonl',dest/'test.jsonl'])
    assert len(train)==len(test)==8
    assert not {r['image'] for r in train} & {r['image'] for r in test}
    assert all(r['options'][ord(r['answer'])-65]==r['label'] for r in train+test)
    out=tmp_path/'results.json'
    subprocess.run([sys.executable,'evaluate.py','--questions',str(dest/'test.jsonl'),'--dry_run','--out',str(out)],check=True)
    r=json.loads(out.read_text()); assert r['dry_run'] and r['n_questions']==8
    assert 0<=r['ci95'][0]<=r['accuracy']<=r['ci95'][1]<=1
