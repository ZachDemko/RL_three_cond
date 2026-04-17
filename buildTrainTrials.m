function trainTrials = buildTrainTrials(numPairReps)
    % Two stimulus pairs: [A,B] with 80/20; [C,D] with 60/40
    numStimPairs = 2;

    % IDs 1..4 -> row-wise pairs [1 2; 3 4]
    stimPairs = reshape(1:(numStimPairs*2), 2, numStimPairs)';

    % Reward probabilities (per column = left/right member of the pair)
    pReward = nan(size(stimPairs));
    pReward(1,:) = [0.80, 0.20];  % Pair #1
    pReward(2,:) = [0.60, 0.40];  % Pair #2

    % Repeat pairs
    stimPairs = repmat(stimPairs, numPairReps, 1);
    pWin      = repmat(pReward,  numPairReps, 1);

    % Randomize left/right
    swapSides = rand(size(stimPairs,1),1) > 0.5;
    stimPairs_swapped = stimPairs;
    stimPairs_swapped(swapSides,:) = [stimPairs(swapSides,2), stimPairs(swapSides,1)];

    pWin_swapped = pWin;
    pWin_swapped(swapSides,:) = [pWin(swapSides,2), pWin(swapSides,1)];

    % Instantiate outcomes 0/1 for reward context
    stimReward = 1*(rand(size(stimPairs_swapped)) <= pWin_swapped);

    % Build table
    trainTrials = table();
    trainTrials.stimPairs     = stimPairs_swapped;  % [leftID rightID]
    trainTrials.pWin          = pWin_swapped;       % [pWinLeft pWinRight]
    trainTrials.stimReward    = stimReward;         % [0/1 per side; in LOSS we’ll remap]
    trainTrials.respKey       = nan(size(stimPairs_swapped,1),1);
    trainTrials.RT            = nan(size(stimPairs_swapped,1),1);
    trainTrials.chosenStimID  = nan(size(stimPairs_swapped,1),1);
    trainTrials.chosenOutcome = nan(size(stimPairs_swapped,1),1);
    trainTrials.isWin         = nan(size(stimPairs_swapped,1),1);

    % Shuffle presentation order within this set
    trainTrials = trainTrials(randperm(size(trainTrials,1)),:);
    trainTrials.trialID = (1:height(trainTrials))';
end