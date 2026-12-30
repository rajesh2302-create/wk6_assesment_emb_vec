collected 6 items                                 

test_app.py::test_health PASSED             [ 16%]
test_app.py::test_auth_required PASSED      [ 33%]
test_app.py::test_upload_docs PASSED        [ 50%]
test_app.py::test_search_fields PASSED      [ 66%]
test_app.py::test_top_k_validation PASSED   [ 83%]
test_app.py::test_filters PASSED            [100%]



Config A (MiniLM, chunk 120): {'hit@1': 1.0, 'hit@3': 1.0, 'hit@5': 1.0, 'MRR': 1.0}
Config B (MPNet,  chunk 60) : {'hit@1': 1.0, 'hit@3': 1.0, 'hit@5': 1.0, 'MRR': 1.0}
Winner: Config A (higher MRR and top-rank accuracy)


INFO:     127.0.0.1:53323 - "POST /documents HTTP/1.1" 200 OK
INFO:     127.0.0.1:63975 - "POST /search HTTP/1.1" 200 OK
