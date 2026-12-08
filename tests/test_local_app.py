import json, threading, unittest, urllib.request, urllib.error, tempfile
from pathlib import Path
from http.server import ThreadingHTTPServer
from PIL import Image
from bacag.local_app import create_handler

class LocalAppTests(unittest.TestCase):
    def test_local_app_generates_preview_and_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"assets").mkdir()
            Image.new("RGB",(160,120),"white").save(root/"assets/bg.png")
            server=ThreadingHTTPServer(("127.0.0.1",0),create_handler(root))
            thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
            base=f"http://127.0.0.1:{server.server_port}"
            try:
                payload={"background":"assets/bg.png","layout":{"headline":{"x":.1,"y":.1,"width":.8,"height":.3}},
                         "copy_fields":{"headline":"Local test"}}
                req=urllib.request.Request(base+"/generate",data=json.dumps(payload).encode(),
                    headers={"Content-Type":"application/json"},method="POST")
                with urllib.request.urlopen(req) as response:
                    result=json.loads(response.read())
                self.assertTrue(result["validation"]["passed"])
                with urllib.request.urlopen(base+"/output/creative.png") as response:
                    self.assertEqual(response.status,200)
                bad={**payload,"background":"../../etc/passwd"}
                req=urllib.request.Request(base+"/generate",data=json.dumps(bad).encode(),
                    headers={"Content-Type":"application/json"},method="POST")
                with self.assertRaises(urllib.error.HTTPError) as ctx: urllib.request.urlopen(req)
                self.assertEqual(ctx.exception.code,400)
            finally:
                server.shutdown(); thread.join(); server.server_close()

if __name__=="__main__": unittest.main()
