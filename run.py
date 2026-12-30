from pathlib import Path
import os,sys,threading,webbrowser
import uvicorn
if __name__=='__main__':
    os.chdir(Path(__file__).resolve().parent)
    if '--open' in sys.argv:
        threading.Timer(2,webbrowser.open,args=['http://127.0.0.1:8000']).start()
    uvicorn.run('server:app',host='127.0.0.1',port=8000)
