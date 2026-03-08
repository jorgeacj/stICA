function [saveFR,refnum] = SyncMUs(saveFR,snk,FR)

DATA=cell2struct(saveFR,{'fp'},1);

% Går igenom alla MUs i muskeln och synkroniserar AP i varje MU
% CGR: Välj referens MU slumpmässigt

jitterSD_CONST = (2e-3)*FR; % Neuromuscular jitter SD (2 ms vid 1 kHz)

refnum = floor((length(DATA))*rand)+1;
tmp = DATA(refnum); DATA(refnum) = DATA(1); DATA(1) = tmp;

numFpRef = length(DATA(1).fp);

for indMU = 2:length(DATA)
    f = 1; % synkade firings
    I = zeros(1,numFpRef);
    numFpMU = length(DATA(indMU).fp);

    for k = 1:numFpRef % Första MUs AP används som referens till andra MUs AP för ev. synkronisering

        % Synka individuella pulser ?
        if rand < snk

            % Beräknar avståndet mellan fp i referens MU till de andra fp i de MU som ska synkroniseras
            skillnad = abs( DATA(1).fp(k) - [DATA(indMU).fp(1:numFpMU)] );

            % Sorterar pulsavståndet mellan referenspulsen och de pulser som kan synkroniseras
            [~,ind] = sort(skillnad); 
            I(f) = ind(1);  % ind(1) sparar index på den puls som är närmast ref. pulsen
            j = 1;

            % f = 1 så är det den första pulsen som ska synkroniseras men om
            % f > 1 kollar jag om den pulsen har synkroniserats tidigare
            if f > 1
                j = 1;
                Asum = 1;

                % kontrollerar att ingen puls som synkroniserats tidigare synkroniseras om
                while Asum >= 1

                    if j == numFpMU+1 % om DATA(1) har fler pulser än DATA(i) så kopieras extra pulsen från ref MU till den MU som ska synkas
                        DATA(indMU).fp(numFpMU+1) = DATA(1).fp(numFpRef);
                        Asum = 0;
                    elseif j < numFpMU+1   
                        Asum = sum(I(1:f-1) == ind(j)); 
                        if Asum == 1 % Om pulsen redan har synkroniserats gå vidare till nästa puls i den aktuella MU
                            j = j + 1;
                        end
                    end

                end
                    %koll2 = length(DATA(i).fp)
            end

            if j == numFpMU+1
                I(f) = numFpMU+1;
            elseif j < numFpMU+1
                I(f) = ind(j);
            end

            % Synkronisera den puls som ligger närmast referenspulsen, med
            % 2ms gaussian SD (synaptic jitter...)
            DATA(indMU).fp(I(f)) = DATA(1).fp(k) + jitterSD_CONST*randn;
            f = f + 1;
        end

    end %slut på k forloopen som synkroniserar individuella MU


    % om antalet pulser den MU som ska synkroniseras är fler än referenspulserna så synkroniseras den extra pulsen  
    if rand < snk %Om detta uppfylls ska sista pulsen i MU synkroniseras till referenspulsen
        if numFpMU > numFpRef
            for x = 1:numFpMU
                k = find(x == I(:));
                if isempty(k) == 1 
                    hej = x;
                end
            end

             %vilken ref. puls ligger närmast den överblivna pulsen
            skillnad2 = abs( DATA(indMU).fp(hej) - [DATA(1).fp(1:numFpRef)] ); % skillnad i avstånd
            [~,ind2] = sort(skillnad2); % ordnar så att minst avstånd först och pulsnr är kvar
            if ind2(1) > numFpRef % Synkroniserar pulser som ej blivit det 
                DATA(indMU).fp(hej) = DATA(1).fp(numFpRef) + jitterSD_CONST*randn;
            else
                DATA(indMU).fp(hej) = DATA(1).fp(ind2(1)) + jitterSD_CONST*randn; % Synkroniserar den puls i MU som är över till den referens som är närmast
            end
         end

    end % end rand < synk
end % end indMU

saveFR=struct2cell(DATA);


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Ändring av Firingpattern
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% P.fs = 2048;                % Sampling frequency [Hz]
% P.Tmax = 2;                 % Duration of MUAPT [s]
% P.Npoints = P.fs * P.Tmax;  % No of sample points in time signal
% P.IPI  =  33;               % 125; normalt       % Interpulse intervall [ms]
% P.IPIvari  = 4;             % 15; normalt    % Variation in IPI [ms]; (Normal)
% for i = 1:P.Nmu
%     DATA(i).fp = firepattern(P.Npoints, P.IPI*P.fs/1000, P.IPIvari*P.fs/1000);
% end
