import numpy as np
import pandas as pd
grader_function_name = 'grader_01'


def grader_01(functions, variables, caller_userid):
    
    import numpy as np
    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        print ("xxx", f)
        exec(f, namespace)
        
    s_operation = namespace['operation']

    def t_operation(X,y,W,b):
        relu = lambda x: x*(x>0)
        return np.mean((relu(X.dot(W)+b)-y)**2)    
    
    error = False
    msg = "testing your code with 100 random data points<br/>"    
    
    for _ in range(10):
        m,n = np.random.randint(5, size=2)+2
        X = np.random.random(size=(m,n))-0.5
        W = np.random.random(size=(n,1))-0.5
        b = np.random.random()-0.5
        y = np.random.random(size=n)-0.5
        
        t_result = t_operation(X,y,W,b)
        s_result = s_operation(X,y,W,b)
        if not np.allclose(t_result, s_result, 1e-4):
            msg += "<b>incorrect result</b>. calling your function with<br/>"
            msg += "<br/>X:<pre>"+str(X)+"</pre>"
            msg += "<br/>y:<pre>"+str(y)+"</pre>"
            msg += "<br/>W:<pre>"+str(W)+"</pre>"
            msg += "<br/>b:<pre>"+str(b)+"</pre>"
            msg += "<hr/>"
            msg += "the expected result was: <tt>"+str(t_result)+"</tt><br/>"
            msg += "the obtained: <tt>"+str(s_result)+"</tt><br/>"
            
            return 0, msg
        
    return 5, '<b>correct</b>'

