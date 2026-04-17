function lossTrialsB = makeLossTrialsFromGain(gainTrialsA)
    lossTrialsB = gainTrialsA;

    % Map using the ORIGINAL values (no cascading overwrite):
    S = gainTrialsA.stimReward;   % 1 = reward, 0 = no reward

    % In loss context: 0 = no loss, -1 = loss
    lossTrialsB.stimReward = zeros(size(S));   % default 0 (no loss)
    lossTrialsB.stimReward(S == 0) = -1;       % trials that were "no reward" become "loss"

    % Use different stimulus IDs for loss images
    maxID = max(gainTrialsA.stimPairs(:));
    lossTrialsB.stimPairs = lossTrialsB.stimPairs + maxID;
end
