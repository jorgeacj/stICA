template0125=reshape(csvread('Twitches/template0125.csv',0,0),[200 200 300]);
template0250=reshape(csvread('Twitches/template0250.csv',0,0),[200 200 300]);
template0375=reshape(csvread('Twitches/template0375.csv',0,0),[200 200 300]);
template0500=reshape(csvread('Twitches/template0500.csv',0,0),[200 200 300]);

K=5; % # MUs
snr_PARAM=40; % Noise
syncParam=0.20; % Synchronization (0.00-1.00)
[Y,S,A,~,~]=SimulationModel(K,snr_PARAM,syncParam,template0125,template0250,template0375,template0500);

% Show velocity sequence
figure(1);
for t=1:size(Y,3)
    imagesc(squeeze(Y(:,:,t)));colormap hot;
    %pause(0.001);
end

% Truth
figure(2);
for i=1:K
    subplot(2,K,i);
    imagesc(squeeze(A(:,:,i)));
    subplot(2,K,i+K);
    plot(S(:,i));
end