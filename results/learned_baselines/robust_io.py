"""Persistence only: no training RNG, numerical or optimizer operations."""
import os,json,time,tempfile,contextlib,errno
from pathlib import Path
class PersistenceError(RuntimeError):pass
class WriterBusy(PersistenceError):pass
@contextlib.contextmanager
def exclusive(path):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 stream=open(path,'a+b');stream.seek(0)
 if os.fstat(stream.fileno()).st_size==0:stream.write(b'0');stream.flush()
 stream.seek(0)
 try:
  if os.name=='nt':
   import msvcrt
   try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
   except OSError as e:raise WriterBusy(str(path)) from e
  else:
   import fcntl
   try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except OSError as e:raise WriterBusy(str(path)) from e
  try:yield
  finally:
   stream.seek(0)
   if os.name=='nt':msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
   else:fcntl.flock(stream,fcntl.LOCK_UN)
 finally:stream.close()
def atomic(path,writer,critical=True,attempts=9,delay=.25,replace=None):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=None;replace=replace or os.replace
 try:
  with exclusive(path.with_name(path.name+'.writer.lock')):
   fd,name=tempfile.mkstemp(prefix=path.name+f'.{os.getpid()}.',suffix='.pending',dir=path.parent);temp=Path(name)
   with os.fdopen(fd,'wb') as stream:
    writer(stream);stream.flush();os.fsync(stream.fileno())
   for i in range(attempts):
    try:replace(temp,path);return True
    except OSError as e:
     transient=isinstance(e,PermissionError) or getattr(e,'winerror',None) in (5,32,33) or e.errno in (errno.EACCES,errno.EBUSY,errno.EPERM)
     if not transient or i==attempts-1:raise
     time.sleep(min(delay*2**i,4.))
 except Exception as e:
  message=f'IO_FAILURE pid={os.getpid()} destination={path} preserved_candidate={temp} critical={critical}: {type(e).__name__}: {e}'
  print(message,flush=True)
  try:
   with open(path.parent/f'io_errors_{os.getpid()}.log','a',encoding='utf-8') as log:log.write(message+'\n');log.flush()
  except OSError:pass
  if critical:raise PersistenceError(message) from e
  return False
def json_write(path,obj,critical=True,**kw):
 data=json.dumps(obj,indent=2).encode();return atomic(path,lambda f:f.write(data),critical,**kw)
def tensor_write(path,obj):
 import torch
 return atomic(path,lambda f:torch.save(obj,f))
def csv_write(frame,path,**kw):
 import io
 compression=kw.pop('compression',None);data=frame.to_csv(index=kw.pop('index',False),**kw).encode()
 if compression=='gzip':
  import gzip
  data=gzip.compress(data,mtime=0)
 return atomic(path,lambda f:f.write(data))
def approved_sources(saved,current,out):
 if saved==current:return True
 p=Path(out)/'io_recovery/source_migration.json'
 if not p.exists():return False
 q=json.loads(p.read_text())
 return q['io_only_verified'] is True and saved==q['old_training_source_hashes'] and current==q['new_training_source_hashes']
