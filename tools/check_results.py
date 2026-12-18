"""Check manuscript summaries and recompute AP/AUC from tied-score counts."""
import csv
import gzip
import math
import statistics
from pathlib import Path
D = Path(__file__).resolve().parents[1] / 'results'

def read(name):
    with (D / (name + '.tsv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))

def check(value, message):
    if not value:
        raise ValueError(message)

def metrics(rows):
    """Each tuple is (score, positive count, background count) at one distinct score."""
    rows = sorted(rows, reverse=True)
    p, n = sum(x[1] for x in rows), sum(x[2] for x in rows)
    check(p > 0 and n > 0, 'Both classes required')
    tp = fp = wins2 = 0
    ap = []
    prev = math.inf
    for score, a, b in rows:
        check(0 <= score < prev and score <= 1 and min(a,b) >= 0 and a+b > 0, 'Invalid score group')
        prev = score
        wins2 += b * (2*tp + a)
        tp, fp = tp+a, fp+b
        ap.append((a/p) * (tp/(tp+fp)))
    return p, n, math.fsum(ap), wins2/(2*p*n)

def main():
    cv = read('cross_validation')
    check(len(cv) == 15, 'Expected three configurations and five folds')
    expected = {'One-hot+Signal':('0.9571','0.9829'), 'CFR-off':('0.9570','0.9827'),
                'NanoFlank-m6A':('0.9574','0.9827')}
    for model,pair in expected.items():
        rows = sorted((x for x in cv if x['model']==model), key=lambda x:int(x['fold']))
        check([x['fold'] for x in rows] == list('01234'),model)
        if model=='NanoFlank-m6A':
            check([int(r['best_epoch']) for r in rows]==[4,5,3,4,6], 'Epoch mismatch')
        for k,e in zip(['ap','roc_auc'],pair):
            values = [float(x[k]) for x in rows]
            avg,sd=statistics.mean(values),statistics.stdev(values)
            check(f'{avg:.4f}'==e, f'{model}: wrong {k}')
            print(f'{model}: {k} {avg:.4f} (sample SD {sd:.4f})')
    whole, test, dev = read('dataset')
    folds=read('fold_sizes')
    check(len(folds)==5,'Expected five validation folds')
    for k in ('components','windows','candidates','reference_positive','background'):
        check(int(test[k])+int(dev[k])==int(whole[k]),k)
    for k,v in [('windows','windows'),('candidates','candidates'),('positive','reference_positive')]:
        check(sum(int(x['validation_'+k]) for x in folds)==int(dev[v]), k)
        check(all(int(x['training_'+k])+int(x['validation_'+k])==int(dev[v]) for x in folds),k)
    testrow, = read('candidate_test')
    sites = read('shared_sites')
    check(len(sites)==5 and all(int(r['sites'])==465 and int(r['reference_positive'])==397 and int(r['background'])==68 for r in sites),'Site totals')
    check(all(test[k]==testrow[k] for k in ('windows','reference_positive','background')), 'Test counts')
    check(int(testrow['candidate_observations'])==int(test['candidates']), 'Test observations')
    check(len(read('retrieval'))==6,'Intervention table')
    crop,=read('cropping')
    check(int(crop['validation_sites'])==int(crop['reference_positive'])+int(crop['background'])==4800,'Crop sample')
    for filename, refs in [('candidate_score_counts.tsv.gz',[testrow]),('site_score_counts.tsv.gz',sites)]:
        path=D/filename
        check(path.is_file(), 'Missing score counts: '+filename)
        groups={}
        with gzip.open(path,'rt',newline='',encoding='utf-8') as f:
            for row in csv.DictReader(f, delimiter='\t'):
                groups.setdefault(row['method'],[]).append((float(row['score']), int(row['positive']),int(row['background'])))
        check(set(groups)=={r.get('model',r.get('method')) for r in refs}, 'Methods')
        for ref in refs:
            model=ref.get('model',ref.get('method'))
            a,b,ap,auc=metrics(groups[model])
            check(a==int(ref['reference_positive']) and b==int(ref['background']), 'Counts')
            for k,val in [('ap',ap),('roc_auc',auc)]:
                check(f'{val:.4f}'==f"{float(ref[k]):.4f}",f'{model} {k} mismatch')
            print(f'{filename} {model}: AP {ap:.4f}, ROC-AUC {auc:.4f}')
    print('All available checks passed.')
if __name__=='__main__':
    main()
