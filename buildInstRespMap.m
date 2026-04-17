function [backKeys, nextKeys] = buildInstRespMap(ioStruct, numInstructions)
    % define forward/back keys for each screne (default to arrow keys)
    backKeys = repmat({KbName('leftarrow')}, numInstructions, 1);
    nextKeys = repmat({KbName('rightarrow')}, numInstructions, 1);
    % define response keys the move them forward
    nextKeys{5} = ioStruct.respKey_1;
    nextKeys{20} = KbName('K');
    nextKeys{22} = KbName('F');
    nextKeys{24} = KbName('J');
    nextKeys{26} = KbName('F');
    nextKeys{28} = KbName('J');
    nextKeys{30} = KbName('F');
    nextKeys{32} = KbName('J');
    nextKeys{36} = KbName('space');
end