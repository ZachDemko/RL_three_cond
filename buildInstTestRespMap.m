function [backKeys, nextKeys] = buildInstTestRespMap(ioStruct, numInstructions)
    % define forward/back keys for each screne (default to arrow keys)
    backKeys = repmat({KbName('leftarrow')}, numInstructions, 1);
    nextKeys = repmat({KbName('rightarrow')}, numInstructions, 1);
    % define response keys the move them forward
    nextKeys{2} = ioStruct.respKey_1;
    nextKeys{5} = KbName('space');
end