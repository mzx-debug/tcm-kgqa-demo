import unittest
from concurrent.futures import ThreadPoolExecutor
from tcm_kgqa.batching import BatchingChat

class BatchTests(unittest.TestCase):
    def test_concurrent_results_remain_attached_to_their_request(self):
        class Chat:
            def complete_many(self,requests):return [{"id":p["id"]} for task,p in requests]
        batch=BatchingChat(Chat(),max_batch=4)
        try:
            with ThreadPoolExecutor(max_workers=8) as pool:
                results=list(pool.map(lambda i:batch.complete("relations",{"id":i}),range(24)))
            self.assertEqual([r["id"] for r in results],list(range(24)))
        finally:batch.close()
    def test_one_invalid_response_does_not_discard_other_responses(self):
        class Chat:
            def complete_many(self,requests):
                return [ValueError("bad JSON") if p["id"]==1 else {"id":p["id"]} for t,p in requests]
        batch=BatchingChat(Chat())
        try:
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures=[pool.submit(batch.complete,"relations",{"id":i}) for i in range(3)]
                self.assertEqual(futures[0].result(),{"id":0})
                with self.assertRaises(ValueError):futures[1].result()
                self.assertEqual(futures[2].result(),{"id":2})
        finally:batch.close()
