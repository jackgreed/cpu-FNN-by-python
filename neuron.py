import math
import random
class singleNeuron:
    def __init__(self,actFuction,dactFuction,input_size=0):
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
    def backward(self,next_w,next_grad_b):
        self.grad_b = 0.0
        self.grad_w = []
        for i in range(len(next_w)):
            self.grad_b += next_grad_b[i] * next_w[i] * self.dactivate(self.output)
        for i in range(len(self.input)):
            self.grad_w.append(self.grad_b * self.input[i])
        return self.grad_w, self.grad_b
    def update(self,lr):
        for i in range(len(self.w)):
            self.w[i]-=lr*self.grad_w[i]
        self.b-=lr*self.grad_b
class layerNeuron:
    def __init__(self,actFuction,dactFuction,input_size,layer_size):
        self.group=[]
        self.input=[]
        self.output=[]
        for i  in range(layer_size):
            self.group.append(singleNeuron(actFuction,dactFuction,input_size))
    
    def forward(self,x):
        self.input = x
        self.output = []
        for i in range(len(self.group)):
            self.output.append(self.group[i].forward(x))
        return self.output
    
    def backward(self,next_w,next_grad_b):
        result_grad_w = []
        result_grad_b = []
        for i in range(len(self.group)):
            # 为每个神经元提取对应的权重
            temp_w = []
            for j in range(len(next_w)):
                temp_w.append(next_w[j][i])
            grad_w, grad_b = self.group[i].backward(temp_w, next_grad_b)
            result_grad_w.append(grad_w)
            result_grad_b.append(grad_b)
        return result_grad_w, result_grad_b
    
    def get_w(self):
        result = []
        for i in range(len(self.group)):
            result.append(self.group[i].w)
        return result
    
    def get_grad_b(self):
        result = []
        for i in range(len(self.group)):
            result.append(self.group[i].grad_b)
        return result
    
    def update(self,lr):
        for i in range(len(self.group)):
            self.group[i].update(lr)
