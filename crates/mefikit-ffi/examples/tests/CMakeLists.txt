add_executable(mefikit_cpp_tests test_transfers.cpp)
target_link_libraries(mefikit_cpp_tests PRIVATE mefikit::mefikit)
add_test(NAME mefikit_cpp_tests COMMAND mefikit_cpp_tests)

add_executable(mefikit_cpp_api_tests test_api.cpp)
target_link_libraries(mefikit_cpp_api_tests PRIVATE mefikit::mefikit)
add_test(NAME mefikit_cpp_api_tests COMMAND mefikit_cpp_api_tests)
