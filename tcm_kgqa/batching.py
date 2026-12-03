"""Concurrent extraction requests share one model generation thread."""
from concurrent.futures import Future
from queue import Queue,Empty
from threading import Thread
from time import monotonic

class BatchingChat:
    def __init__(self,chat,max_batch=4,collect_seconds=0.03):
        if max_batch<1:raise ValueError("max_batch must be positive")
        self.chat,self.max_batch,self.collect_seconds=chat,max_batch,collect_seconds
        self.queue=Queue();self.closed=False
        self.thread=Thread(target=self._run,daemon=True);self.thread.start()
    def complete(self,task,payload):
        if self.closed:raise RuntimeError("Batching chat is closed")
        future=Future();self.queue.put((task,payload,future))
        return future.result()
    def _run(self):
        while True:
            first=self.queue.get()
            if first is None:return
            batch=[first];deadline=monotonic()+self.collect_seconds;stop=False
            while len(batch)<self.max_batch:
                remaining=deadline-monotonic()
                if remaining<=0:break
                try:request=self.queue.get(timeout=remaining)
                except Empty:break
                if request is None:stop=True;break
                batch.append(request)
            try:
                values=self.chat.complete_many([(t,p) for t,p,f in batch])
                if len(values)!=len(batch):raise ValueError("Batch output count mismatch")
            except Exception as exc:
                values=[exc]*len(batch)
            for (task,payload,future),value in zip(batch,values):
                if future.cancelled():continue
                if isinstance(value,Exception):future.set_exception(value)
                else:future.set_result(value)
            if stop:return
    def close(self):
        self.closed=True;self.queue.put(None);self.thread.join()
