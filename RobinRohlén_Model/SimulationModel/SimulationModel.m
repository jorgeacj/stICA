function [y,y_MAT,true_label_MAT,saveFR,overlap_VEC]=SimulationModel(K,snr_PARAM,sync_PARAM,template0125,template0250,template0375,template0500)
% ***********************************************************************
% ***********************************************************************
%
% Tissue velocity simulation for active motor units in skeletal muscle
% under isometric contraction with a cross-sectional view.
%
% Spatio-temporal mechanical twitches are based on the experimental
% electro-stimulated twitches from Deffieux et al. (2008), but with
% additional territory assumptions (shape and spread). The templates
% have been generated from COMSOLNote that the contraction part is
% very stable but the relaxation phase has some wobbly behaviour due
% to that the original displacement waveform has this wobbly behaviour
% and numerical integration amplifies it.
%
% If using this function, please cite:
%
% Rohlén, R., Stålberg, E., Stöverud, K. H., Yu, J., & Grönlund, C. (2020).
% A method for identification of mechanical response of motor units in
% skeletal muscle voluntary contractions using ultrafast ultrasound
% imaging-simulations and experimental tests. IEEE Access, 8, 50299-50311.
%
% Robin Rohlén
% Department of Radiation Sciences, Umeå University, Sweden
% 2019-11-16
%
% ***********************************************************************
% ***********************************************************************

% Initialize
T = 5; % seconds
Depth = 40; % mm
Width = Depth; % mm

% Frame rate (Hz)
Fsamp = 1000;
% Time samples
Nsamp = Fsamp*T;
% Samples in y
Ny = 100;
% Samples in x
Nx = 100;

% Simulate IPIs (8-13 Hz firing rate)
IPI_VECT = round(Fsamp/13+(Fsamp/8-Fsamp/13).*rand(1,K));

% Simulate between four (templates) territory sizes
Select_Size_MU_VECT = round(1+(4-1).*rand(1,K));
Sizes = [1.25 2.5 3.75 5.0].*(Nx/Width); % times 2?
Size_MU_VECT=Sizes(Select_Size_MU_VECT);

% Set territories' positions
pos_x_VECT = round(max(Size_MU_VECT)+1 + ceil((Nx-2*max(Size_MU_VECT)-1) .*abs(rand(1,K))));
pos_y_VECT = round(max(Size_MU_VECT)+1 + ceil((Ny-2*max(Size_MU_VECT)-1) .*abs(rand(1,K))));

% IPI variation
Jitter_PARAM = 0.02;

% Tissue velocity matrix
y = zeros(Nx,Ny,Nsamp);

% Time activations/responses
y_MAT = zeros(Nsamp,K);

% Spatial truth: True pixel identities
true_label_MAT = zeros(Nx,Ny,K);

% Length of waveform in samples
L=size(template0125,3);

% Samples from start to "peak"
d2peak=38;

% ***********************************************************************
% ***********************************************************************

% Generate firing patterns
saveFR=[];
for k = 1:K
    IPI = IPI_VECT(k);
    start = ceil(38*rand); % Add a random initial starting point
    j=1;
    % For every firing
    for ind = 1:IPI:(Nsamp-L)
        jitter = round(Jitter_PARAM*IPI*randn); % Test abs just for fun
        if (start+ind+jitter) < 0
            jitter = 0;
        end
        if start+jitter+ind+L <= Nsamp
            saveFR{k}(j)=start+ind+jitter+d2peak; % 38 samples from start to "peak"
            j=j+1;
        end
        start=0;
    end
end

% Synchronization
[saveFR,~]=SynchronizeMUs(saveFR,sync_PARAM,Fsamp);

% Convolve spatio-temporal mechanical response with firing pattern
for k = 1:K
    ytmptmp=zeros(Nx,Ny,Nsamp);
    
    if Select_Size_MU_VECT(k)==1
        Z2=template0125;
    elseif Select_Size_MU_VECT(k)==2
        Z2=template0250;
    elseif Select_Size_MU_VECT(k)==3
        Z2=template0375;
    else
        Z2=template0500;
    end
    
    pos_y = pos_y_VECT(k);
    pos_x = pos_x_VECT(k);
    yind=(101-pos_x):(200-pos_x);
    xind=(101-pos_y):(200-pos_y);
    
    % For every firing
    for ind = 1:length(saveFR{k})
        % Remove 38 samples to get to beginning to waveform
        saveFR{k}=ceil(saveFR{k});
        indind=saveFR{k}(ind)-d2peak+(1:L);
        if indind(end)+L <= Nsamp
            ytmptmp(:,:,indind)=ytmptmp(:,:,indind)+Z2(xind,yind,:);
        else
            saveFR{k}(ind:end)=[];
            break;
        end
    end
    % Temporal truth
    y_MAT(:,k)=squeeze(ytmptmp(pos_x,pos_y,:));
    
    % Spatial truth
    Size_MU = Size_MU_VECT(k);
    st_strel = strel('disk', round(Size_MU), 0); % 2.5mm is 6.25, but rounded of to 6...
    Mask = double(getnhood(st_strel));
    
    pos_y = pos_y_VECT(k);
    pos_x = pos_x_VECT(k);
    
    Nm = size(Mask,1);
    Mask_TMP = zeros(Ny,Nx);
    
    for indx = 1:Nm
        for indy = 1:Nm
            Mask_TMP(pos_y+indy-2-(Nm-1)/2, pos_x+indx-2-(Nm-1)/2) = Mask(indy, indx);
        end
    end
    true_label_MAT(:,:,k) = Mask_TMP;
    
    % Superposition
    y = y + ytmptmp;
end

% Add white noise
Noise_CONST = std(y(:))*10^(-snr_PARAM/20);
for t = 1:size(y,3)
    y(:,:,t) = y(:,:,t) + Noise_CONST.*randn(size(y,1), size(y,2));
end

% Remove first and last samples
y=y(:,:,1001:4000);
y_MAT=y_MAT(1001:4000,:);

for k=1:K
    saveFR{k}(saveFR{k}<1001 | saveFR{k}>4000)=[];
    saveFR{k}=saveFR{k}-1000;
end

% Calculate overlap
overlap_VEC=CalculateOverlap(true_label_MAT);

% ***********************************************************************
% ***********************************************************************