"""Render the public Markdown view without publishing local-only experiment files."""
import os,re,posixpath,subprocess
from pathlib import Path
LINK=re.compile(r'(!?)\[([^\]\n]*)\]\(([^)\n]+)\)')
NOTE='标有“〔本机归档〕”的材料保存在完整工程中。GitHub版仅收录关键步骤、逐例结果和代表性录像。'
def prepare(repo,root,names):
    existing=set(subprocess.check_output(['git','-C',str(repo),'-c','core.quotePath=false','ls-tree','-r','--name-only','HEAD','--','XGO-Duck/']).decode().splitlines())
    available=existing|set(names)
    dirs=set()
    for path in available:
        while '/' in path:
            path=posixpath.dirname(path)
            dirs.add(path)
    results={}
    for file in list(names):
        if not file.endswith('.md'):continue
        content=names[file].decode()
        local=set()
        def change(m):
            image,label,target=m.groups()
            if target.startswith(('#','/')) or ':' in target:return m[0]
            dest=posixpath.normpath(posixpath.join(posixpath.dirname(file),target.split('#')[0]))
            if dest in available or dest in dirs:return m[0]
            assert dest.startswith('XGO-Duck/'),dest
            src=root/dest[len('XGO-Duck/'):]
            assert src.exists(),(file,dest)
            assert '-->' not in target and not re.search(r'(?i)(/home/|/users/|/mnt/[a-z]/|github_pat_)',target)
            local.add(dest)
            # Retain the exact relative pointer in the Markdown source for full-archive readers.
            return (label or posixpath.basename(dest))+'〔本机归档〕<!-- '+target+' -->'
        view=LINK.sub(change,content)
        if local:
            head,body=view.split('\n',1)
            names[file]=(head+'\n\n> '+NOTE+'\n'+body).encode()
            results[file]=len(local)
    print('Local archive targets',results)
    return results
