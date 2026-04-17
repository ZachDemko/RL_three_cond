function testTrials = buildTestTrialsAllPairs(trainTrials, numReps)
    if nargin < 2 || isempty(numReps), numReps = 1; end

    % Unique stimulus IDs from training
    if istable(trainTrials)
        stimIDs = unique(trainTrials.stimPairs(:));
    else
        stimIDs = unique(trainTrials(:));
    end
    stimIDs = stimIDs(:)';  nStim = numel(stimIDs);

    % All unordered pairs (i<j)
    basePairs = nchoosek(stimIDs, 2);   % 28 rows for nStim=8

    % Repeat each pair numReps times
    allPairs = repelem(basePairs, numReps, 1);

    % Balanced left/right assignment per unordered pair when numReps is even
    stimPairs = allPairs;
    if mod(numReps,2) == 0
        % For each unique row in basePairs, assign exactly numReps/2 swaps
        half = numReps/2;
        idx = 1;
        for r = 1:size(basePairs,1)
            blk = idx:(idx+numReps-1);
            % first half not swapped, second half swapped (then shuffle within block)
            block = allPairs(blk,:);
            blockLR = [block(1:half,:); fliplr(block(half+1:end,:))];
            order = randperm(numReps);
            stimPairs(blk,:) = blockLR(order,:);
            idx = idx + numReps;
        end
    else
        % Fallback random left/right when numReps is odd
        swap = rand(size(allPairs,1),1) > 0.5;
        stimPairs(swap,:) = fliplr(stimPairs(swap,:));
    end

    % Build table
    testTrials = table();
    testTrials.stimPairs     = stimPairs;
    testTrials.stimReward    = zeros(size(stimPairs));      % unused in test
    testTrials.pWin          = zeros(size(stimPairs));      % unused in test
    testTrials.trialType     = zeros(size(stimPairs,1),1);  % neutral
    testTrials.isTrain       = zeros(size(stimPairs,1),1);  % no feedback
    testTrials.respKey       = nan(size(stimPairs,1),1);
    testTrials.RT            = nan(size(stimPairs,1),1);
    testTrials.chosenStimID  = nan(size(stimPairs,1),1);
    testTrials.chosenOutcome = nan(size(stimPairs,1),1);
    testTrials.tokenDelta    = zeros(size(stimPairs,1),1);
    testTrials.isWin         = nan(size(stimPairs,1),1);

    % Shuffle trial order
    testTrials = testTrials(randperm(height(testTrials)), :);

    fprintf('Test will include %d pairs from %d stimuli (reps=%d).\n', ...
        height(testTrials), nStim, numReps);
end