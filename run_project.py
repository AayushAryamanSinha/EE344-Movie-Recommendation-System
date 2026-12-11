"""Execute the notebook and generate the five-page report from its measured results."""
import argparse, os, json
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from make_report import make_report

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo-url',required=True,help='Public GitHub repository URL')
    parser.add_argument('--demo',action='store_true',help='Synthetic smoke test only; not MovieLens')
    args=parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    if not args.repo_url.startswith('https://github.com/'):
        parser.error('Provide a GitHub repository URL.')
    notebook=nbformat.read('experiment_template.ipynb',as_version=4)
    notebook.cells[1].source=notebook.cells[1].source.replace('DEMO = False',f'DEMO = {args.demo}')
    NotebookClient(notebook,timeout=1200,kernel_name='python3').execute()
    nbformat.write(notebook,'experiments.ipynb')
    make_report(args.repo_url)
    print('Created experiments.ipynb, results/, and report.pdf')
if __name__=='__main__': main()
