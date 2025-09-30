clc,clear;
clear all;
clear memory;

load 3sources
%load bbcsport_2view
X=X; 
Y=double(Y);
nv = length(X);


c = length(unique(Y));         

gamma = 1.8; 
lam=0.1;
RESULT=[];T=[];
numanchor =20;
An=[];
for i=1:nv
    An(i)= numanchor;
end

[Result, t,Iter,Loss] = FMCGS(X, Y, An, gamma,lam);


disp(Result)