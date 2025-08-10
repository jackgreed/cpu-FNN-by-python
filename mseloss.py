import random
def mse_loss(y_pred,y_true):
    return (y_pred-y_true)**2
class mseOutput:
    def __init__(self,actFuction,dactFuction,input_size):
        self.w=[random.uniform(-1,1)for _ in range(input_size)]
        self.b=random.uniform(-1,1)
        self.input=[]
        self.output=0.0
        self.grad_b=0.0
        self.grad_w=[]
        self.activate=actFuction
        self.dactivate=dactFuction
    def forward(self,x):
        self.input=x
        if len(self.w) != len(x):
            self.w=[random.uniform(-1,1)for _ in range(len(x))]
        self.output=0
        for i in range(len(x)):
            self.output+=x[i]*self.w[i]
        self.output+=self.b
        self.output=self.activate(self.output)
        return self.output
    def loss(self,y_true):
        return mse_loss(self.output,y_true)
    def backward(self,y_true):
        self.grad_b=0
        self.grad_w=[]
        self.grad_b=2*(self.output-y_true)*self.dactivate(self.output)
        for i in range(len(self.input)):
            self.grad_w.append(self.grad_b*self.input[i])
        return self.grad_w,self.grad_b
    def update(self,lr):
        for i in range(len(self.w)):
            self.w[i]-=lr*self.grad_w[i]
        self.b-=lr*self.grad_b
    def get_w(self):
        return self.w
    def get_grad_b(self):
        return self.grad_b