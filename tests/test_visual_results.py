import csv
import json
from PIL import Image
from compare import compare_questions
from visual_results import save_comparison


def test_paired_comparison(tmp_path):
    p=tmp_path/'fish.png'
    Image.new('RGB',(64,64),(30,100,150)).save(p)
    rows=[dict(image=str(p),question='Which organism?',options=['fish','crab'],answer='A',label='fish')]
    seen=[]
    def fake_answer(im,prompt,tokens):
        seen.append((im.size,prompt,tokens))
        return 'A'
    results=compare_questions(rows,fake_answer,('none','both'),tmp_path/'out',False,figures=tmp_path/'fig')
    assert len(seen)==2 and seen[0]==seen[1]
    assert all(r['accuracy']==1 and r['per_class_count']=={'fish':1} for r in results)
    assert len(list(csv.DictReader((tmp_path/'out/predictions.csv').open())))==2
    assert len(json.loads((tmp_path/'out/metrics.json').read_text()))==2
    for name in ['accuracy_comparison.png','per_class_accuracy.png','evaluation_example.png']:
        with Image.open(tmp_path/'fig'/name) as im: im.verify()


def test_image_export(tmp_path):
    im=Image.new('RGB',(40,40),(30,100,150))
    p=save_comparison({'none':im,'clahe':im},'What is visible?',{'none':'Fish','clahe':'Fish'},tmp_path/'figure.png')
    with Image.open(p) as result: result.verify()
