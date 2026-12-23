import batch, os

def start():
    os.environ['Q_VAC'] = '1'
    os.environ['QUICK'] = '1'
    batch.start()
