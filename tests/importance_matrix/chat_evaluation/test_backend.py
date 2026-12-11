# Run with python -m pytest tests/importance_matrix/chat_evaluation/test_backend.py.
"""Offline checks: mock llama.cpp API; no models or network required."""

from src.importance_matrix.chat_evaluation.backend import GGUFGenerationLM


def test_chat_backend():
    class Reply:
        def __init__(self, output):self.output=output
        def raise_for_status(self):pass
        def json(self):return self.output
    class Session:
        def __init__(self, output):self.output=output;self.sent=[]
        def post(self,url,json,timeout):
            self.sent.append((url,json,timeout));return Reply(self.output)
    class Req:
        args=('Question: 2 + 2?\nAnswer:',{'until':['\n'],'max_gen_toks':100})
    chat=GGUFGenerationLM('http://127.0.0.1:8080',max_new_tokens=64,prompt_format='chat')
    cs=Session({'choices':[{'message':{'content':'4'}}],'usage':{'completion_tokens':1}})
    chat._local.session=cs
    assert chat._one(Req())=='4'
    url,payload,_=cs.sent[0]
    assert url.endswith('/v1/chat/completions')
    assert payload['messages']==[{'role':'user','content':Req.args[0]}]
    assert payload['max_tokens']==64 and payload['stop']==['\n']
    assert chat.requests_completed==1
    raw=GGUFGenerationLM('http://127.0.0.1:8080',prompt_format='raw')
    rs=Session({'choices':[{'text':'4'}]})
    raw._local.session=rs
    assert raw._one(Req())=='4'
    assert rs.sent[0][0].endswith('/v1/completions') and rs.sent[0][1]['prompt']==Req.args[0]
    assert raw.loglikelihood([])==[]
    try:raw.loglikelihood([Req()]);raise AssertionError('should block loglikelihood')
    except NotImplementedError:pass
    print('Offline backend checks passed: chat template API, raw mode, stops, caps, scoring safety.')
