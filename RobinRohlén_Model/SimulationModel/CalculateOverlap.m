function [overlap_VEC]=CalculateOverlap(true_label_MAT)

K=size(true_label_MAT,3);

overlap_VEC=zeros(1,K);

tmp2=[];
for ind1=1:K
    tmp1=squeeze(true_label_MAT(:,:,ind1));
    for ind2=find((1:K~=ind1)==1)
        tmp2=squeeze(sum(true_label_MAT(:,:,1:K~=ind1),3));
        tmp2(tmp2>0)=1;
    end
    tmp3=sum(cat(3,tmp1,tmp2),3);
    overlap_VEC(ind1)=length(find(tmp3(find(tmp1>0))>1))/length(find(tmp1>0));
end

end