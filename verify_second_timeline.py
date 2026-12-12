"""Check Git ancestry, file bytes and time ordering for the final two experiments."""
from datetime import datetime
import json
from pathlib import Path
import subprocess

from verify_second_release import verify as release, stamp

BASE=Path(__file__).resolve().parent
RES=BASE/'results'


def git(*args):
    return subprocess.check_output(['git',*args],cwd=BASE).decode('ascii').strip()


def added(*files):
    revisions=set()
    for name in files:
        rev=git('log','--diff-filter=A','--format=%H','--',name)
        assert len(rev)==40,name
        assert git('rev-parse',rev+':'+name)==git('hash-object','--no-filters',name),name
        revisions.add(rev)
    commit,=revisions
    return commit,datetime.fromisoformat(git('show','-s','--format=%cI',commit))


def stage(*files):
    return added(*('results/'+s for s in files))


def audit(online):
    assert git('rev-parse','--is-shallow-repository')=='false','Need the full history'
    plan=added('workflow/second_panel.md','workflow/direct_clock.md')
    design=stage('second_scenes.csv','second_members.csv','second_choice.csv')
    code=added('second_infer.py','verify_second_release.py')
    lists=stage('second_ranks.csv.gz','second_views.csv','second_issue.json')
    timer=added('direct_time.py','workflow/second_release.json')
    ink=stage('second_ink.json')
    assert added('second_summary.py','verify_second.py')==ink
    assert git('log','--diff-filter=A','--format=%H','--','verify_direct.py')==ink[0]
    clock=stage('direct_time.json','direct_queries.csv.gz','direct_trials.csv')
    assert added('workflow/clock_event.json')==clock
    dense=stage('second_measure.json','second_patches.csv','second_composites.csv.gz','second_hand.csv.gz')
    commits=[plan,design,code,lists,timer,ink,clock,dense]
    for a,b in zip(commits,commits[1:]):
        assert a[1]<b[1] and git('merge-base',a[0],b[0])==a[0]
    manifest=json.loads((BASE/'workflow/second_release.json').read_bytes())
    release(manifest,online)
    assert manifest['commit']==lists[0]
    read=lambda name:json.loads((RES/(name+'.json')).read_bytes())
    issue,scans,timed,full=map(read,('second_issue','second_ink','direct_time','second_measure'))
    assert code[1]<=stamp(issue['start'])<stamp(issue['end'])<=lists[1]<=stamp(manifest['asset_created_at'])
    assert stamp(manifest['published_at'])<stamp(scans['start_utc'])<stamp(scans['end_utc'])<=ink[1]
    assert ink[1]<=stamp(timed['start'])<stamp(timed['end'])<=clock[1]
    assert clock[1]<=stamp(full['start'])<stamp(full['end'])<=dense[1]
    print('Ordered commits',*(x[0][:9] for x in commits))
    print('Recorded clocks and contents agree. Only the release time is checked with GitHub when --online is passed.')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--online',action='store_true',help='Check release, asset and tag via anonymous HTTPS')
    if not __debug__:
        p.error('Enable assertions')
    audit(p.parse_args().online)
