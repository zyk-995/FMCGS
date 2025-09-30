function [Result, t,Iter1,Loss1] = FMCGS(X, Y, An, gamma,lam)
tic
nv = length(X);
Iter1=[];
Loss1=[];
for i=1:nv
    X{i}=double(X{i});
    X{i}=mapstd(X{i});
end
rand('twister',5489);
Y=double(Y);

maxIter = 50;
c = length(unique(Y));                     
[n,~] = size(X{1});                         
alpha = ones(nv,1)/nv;%权重

W = initialize(n,c);

for v = 1:nv
    H{v} = rand(An(v),c);
end

for v = 1:nv
    [~,d] = size(X{v}); 
    [label, Anchors] = litekmeans(X{v},An(v));%选锚点
    B{v} = ConstructA_NP(X{v}', Anchors');%建图
    L{v}=ConstructA_NP(Anchors', Anchors');
end

%% Optimization

for Iter = 1:maxIter

    TM = 0;
    for v = 1:nv
        TM=TM+(alpha(v)^gamma)*B{v}*H{v};
    end

    TM(isnan(TM)) = 0; % 将 NaN 替换为 0
    TM(isinf(TM)) = 0; 
    [U,BB,V] = svd(TM','econ');
    W = (U*V')';

    for v = 1:nv

        H{v}=H{v}.*((B{v}'*W)./(H{v}+lam*L{v}*H{v}));

    end


    for v = 1:nv
        s{v} = trace((B{v}-W*H{v}')'*(B{v}-W*H{v}'));
        r = 1/(1-gamma);
        loss(v) = (gamma*s{v})^r; 
    end
    alpha = loss./(sum(loss,2));
    Loss=0;
    for u=1:nv
        Loss=Loss+alpha(u)^gamma*(trace(B{u}'*B{u})-2*trace(B{u}'*W*H{u}')+trace(H{u}*W'*W*H{u}'))+lam*trace(H{u}'*L{u}*H{u});
    end
    Iter1=[Iter1,Iter];
    Loss1=[Loss1,Loss];
    %fprintf('iter:%f\t Loss:%f\t\n',Iter,Loss);
end

[~,ind]=max(W,[],2);
Result = ClusteringMeasure(Y, ind);
t=toc;
end
