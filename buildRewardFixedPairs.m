function T = buildRewardFixedPairs(countPerPair, pWins)
% Build reward-context training with canonical pairs AB and CD.
% - Stim IDs: A=1, B=2, C=3, D=4
% - countPerPair: trials per pair (e.g., 48 for 24×2)
% - pWins: 2x2 matrix:
%          row1 = [p(A=win) p(B=win)]  (AB)
%          row2 = [p(C=win) p(D=win)]  (CD)

    if nargin < 1 || isempty(countPerPair), countPerPair = 48; end
    if nargin < 2 || isempty(pWins), pWins = [0.80 0.20; 0.60 0.40]; end

    pairs   = [1 2; 3 4];               % AB, CD
    nPairs  = size(pairs,1);

    T = table();
    allPairs = repelem(pairs, countPerPair, 1);     % repeat rows
    allPwin  = repelem(pWins, countPerPair, 1);

    % Balanced left/right within each canonical pair
    stimPairs = allPairs;
    blkSize   = countPerPair;
    for r = 1:nPairs
        idx  = ( (r-1)*blkSize + 1 ) : (r*blkSize);
        half = floor(blkSize/2);
        block = allPairs(idx,:);
        blockLR = [block(1:half,:); fliplr(block(half+1:end,:))];
        order = randperm(blkSize);
        stimPairs(idx,:) = blockLR(order,:);
        allPwin(idx,:)   = allPwin(idx(order),:);
    end

    % Outcomes per-stimulus draw
    stimReward = double(rand(size(stimPairs)) <= allPwin);  % 1 or 0

    % Pack table
    T.stimPairs      = stimPairs;
    T.pWin           = allPwin;
    T.stimReward     = stimReward;   % gain context: 1/0
    T.respKey        = nan(size(stimPairs,1),1);
    T.RT             = nan(size(stimPairs,1),1);
    T.chosenStimID   = nan(size(stimPairs,1),1);
    T.chosenOutcome  = nan(size(stimPairs,1),1);
    T.isWin          = nan(size(stimPairs,1),1);
end
