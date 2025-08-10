import random
import math
def one_hot(label,num_classes):
    output=[]
    for i in range(num_classes):
        if i==label:
            output.append(1)
        else:
            output.append(0)
    return output
def softmax(z):
    exps=[math.exp(i) for i in z]
    total=sum(exps)
    output=[]
    for i in exps:
        output.append(i/total)
    return output
def cross_entropy(y_pred,y_true):
    eps=1e-8#最小下界
    return -sum(y_true[i]*math.log(y_pred[i]+eps)for i in range(len(y_true)))
class softmaxOutput:
    def __init__(self,input_size,num_classes):
        self.w=[[0.01 for _ in range(input_size)] for _ in range(num_classes)]
        self.b=[0.0 for _ in range(num_classes)]
        self.input=[]
        self.output=[]
        self.grad_w=[]
        self.grad_b=[]
    def forward(self,x):
        self.input=x
        self.output=[]
        for i in range(len(self.w)):
            temp=0.0
            for j in range(len(x)):
                temp+=self.w[i][j]*x[j]
            temp+=self.b[i]
            self.output.append(temp)
        self.output=softmax(self.output)
        return self.output
    def backward(self,y_true):
        self.grad_w=[]
        self.grad_b=[]
        for i in range(len(self.output)):
            self.grad_b.append(self.output[i]-y_true[i])
        for i in range(len(self.output)):
            temp=[]
            for j in range(len(self.input)):
                temp.append(self.grad_b[i]*self.input[j])
            self.grad_w.append(temp)
        return self.grad_w,self.grad_b
    def update(self,lr):
        for i in range(len(self.w)):
            for j in range(len(self.w[i])):
                self.w[i][j] -= lr * self.grad_w[i][j]
            self.b[i] -= lr * self.grad_b[i]
    def loss(self,y_true):
        return cross_entropy(self.output,y_true)
    def get_w(self):
        return self.w
    def get_grad_b(self):
        return self.grad_b
