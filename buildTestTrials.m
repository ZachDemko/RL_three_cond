function testTrials = buildTestTrials(trainTrials, numReps)
% Build test trials from all unique pairs in training (both gain & loss).
% No outcomes, no feedback.

    if istable(trainTrials)
        sp = trainTrials.stimPairs;
    else
        sp = trainTrials; % allow passing just a Nx2 array
    end

    % Unique unordered pairs (so [1 3] same as [3 1])
    spSorted = sort(sp, 2);
    [uniqPairs, ~] = unique(spSorted, 'rows', 'stable');  % keep original order
    numPairs = size(uniqPairs,1);

    % Repeat each pair
    stimPairs = repmat(uniqPairs, numReps, 1);

    % Randomize left/right presentation
    swap = rand(size(stimPairs,1),1) > 0.5;
    stimPairs(swap,:) = [stimPairs(swap,2), stimPairs(swap,1)];

    % Build table
    testTrials = table();
    testTrials.stimPairs    = stimPairs;
    testTrials.stimReward   = zeros(size(stimPairs));   % no outcomes in test
    testTrials.pWin         = zeros(size(stimPairs));   % unused
    testTrials.trialType    = zeros(size(stimPairs,1),1); % neutral
    testTrials.isTrain      = zeros(size(stimPairs,1),1); % no feedback
    testTrials.respKey      = nan(size(stimPairs,1),1);
    testTrials.RT           = nan(size(stimPairs,1),1);
    testTrials.chosenStimID = nan(size(stimPairs,1),1);
    testTrials.chosenOutcome= nan(size(stimPairs,1),1);
    testTrials.tokenDelta   = zeros(size(stimPairs,1),1);
    testTrials.isWin        = nan(size(stimPairs,1),1);

    % Shuffle test trial order
    idx = randperm(height(testTrials));
    testTrials = testTrials(idx,:);
end
